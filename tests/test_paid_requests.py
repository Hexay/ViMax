"""A failed render must keep the paid clips and images that were already in progress."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from agent_runtime.tools import ToolRuntimeContext
from agent_runtime.vimax_adapters import _pipeline_progress
from interfaces import Camera, ImageOutput, ShotBriefDescription, ShotDescription, VideoOutput
from pipelines.script2video_pipeline import Script2VideoPipeline
from utils.rate_limiter import RateLimiter


class FakeProvider:
    """Image and video provider. Names in `bad` fail once each, after `delays[name]` seconds."""

    def __init__(self, bad=(), delays=None, rate_limiter=None):
        self.bad = list(bad)
        self.delays = delays or {}
        self.rate_limiter = rate_limiter
        self.submitted = []
        self.running = set()

    async def _run(self, name):
        if self.rate_limiter:
            await self.rate_limiter.acquire()
        self.submitted.append(name)
        self.running.add(name)
        try:
            await asyncio.sleep(self.delays.get(name, 0.05))
        finally:
            self.running.discard(name)
        if name in self.bad:
            self.bad.remove(name)
            raise RuntimeError(f"rejected {name}")

    async def generate_single_video(self, prompt, reference_image_paths, **kwargs):
        await self._run(prompt.splitlines()[0] if prompt.startswith("clip") else "transition")
        return VideoOutput("bytes", "mp4", b"clip")

    async def generate_single_image(self, prompt, reference_image_paths=(), **kwargs):
        await self._run(prompt.strip().splitlines()[-1])
        return ImageOutput("pil", "png", Image.new("RGB", (16, 9)))


class FakeSelector:
    def __init__(self):
        self.calls = []

    async def select_reference_images_and_generate_prompt(self, available_image_path_and_text_pairs, frame_description):
        self.calls.append(frame_description)
        return {"reference_image_path_and_text_pairs": [], "text_prompt": frame_description}


def _shot(idx, cam_idx=0, variation="small"):
    return ShotDescription(
        idx=idx, cam_idx=cam_idx, is_last=False, visual_desc="v", audio_desc="a", variation_type=variation,
        variation_reason="r", ff_desc=f"first {idx}", lf_desc=f"last {idx}", motion_desc=f"clip {idx}",
        ff_vis_char_idxs=[], lf_vis_char_idxs=[],
    )


class RenderTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch(
            "pipelines.script2video_pipeline.concatenate_video_files",
            side_effect=lambda paths, output: Path(output).write_bytes(b"final"),
        ))

    def seed(self, shots, cameras=None, frames=()):
        cameras = cameras or [Camera(idx=0, active_shot_idxs=[shot.idx for shot in shots])]
        briefs = [ShotBriefDescription(**{k: v for k, v in shot.model_dump().items() if k in ShotBriefDescription.model_fields}) for shot in shots]
        (self.root / "storyboard.json").write_text(json.dumps([brief.model_dump() for brief in briefs]))
        (self.root / "camera_tree.json").write_text(json.dumps([camera.model_dump() for camera in cameras]))
        for shot in shots:
            folder = self.root / "shots" / str(shot.idx)
            folder.mkdir(parents=True)
            (folder / "shot_description.json").write_text(json.dumps(shot.model_dump()))
            if shot.idx in frames:
                Image.new("RGB", (16, 9)).save(folder / "first_frame.png")

    def pipeline(self, provider, candidates=1):
        pipeline = Script2VideoPipeline(object(), provider, provider, str(self.root), num_image_candidates=candidates)
        pipeline.reference_image_selector = FakeSelector()
        pipeline.camera_image_generator.get_new_camera_image = lambda path: ImageOutput("pil", "png", Image.new("RGB", (16, 9)))
        return pipeline

    async def render(self, provider, *, progress=None, candidates=1):
        self.last = self.pipeline(provider, candidates)
        # A shot waiting for a frame that never comes must not hang the render.
        async with asyncio.timeout(5):
            return await self.last(script="s", user_requirement="", style="", characters=[], character_portraits_registry={}, progress=progress)

    def saved(self, pattern="shots/*/video.mp4"):
        return sorted(int(path.parent.name) for path in self.root.glob(pattern))


class RenderFailureTests(RenderTestCase):
    async def test_running_clips_are_saved_and_not_bought_again(self):
        self.seed([_shot(i) for i in range(4)], frames=range(4))
        first = FakeProvider(bad=["clip 1"], delays={"clip 1": 0.01})
        with self.assertRaisesRegex(RuntimeError, "rejected clip 1"):
            await self.render(first)
        self.assertEqual(self.saved(), [0, 2, 3])
        self.assertEqual(first.running, set())

        second = FakeProvider()
        await self.render(second)
        self.assertEqual(second.submitted, ["clip 1"])

    async def test_every_failure_is_reported_and_the_first_is_raised(self):
        self.seed([_shot(i) for i in range(4)], frames=range(4))
        stages = []
        provider = FakeProvider(bad=["clip 0", "clip 2"], delays={"clip 0": 0.06, "clip 2": 0.01})
        with self.assertRaisesRegex(RuntimeError, "rejected clip 2") as caught:
            await self.render(provider, progress=lambda stage, message, metadata: stages.append(stage))
        self.assertEqual(caught.exception.__notes__, ["Also failed: RuntimeError: rejected clip 0"])
        self.assertEqual(stages.count("render_step_failed"), 2)
        self.assertEqual(self.saved(), [1, 3])

    async def test_agent_progress_gives_the_reason_while_clips_are_running(self):
        self.seed([_shot(i) for i in range(2)], frames=range(2))
        provider = FakeProvider(delays={"clip 1": 0.1})
        running, messages = [], []

        def on_event(event):
            if event["progress"]["stage"] == "render_step_failed":
                messages.append(event["progress"]["message"])
                running.extend(provider.running)

        async def refuse(name):
            if name == "clip 0":
                await asyncio.sleep(0.01)
                raise RuntimeError("bad key sk-secret1")
            await FakeProvider._run(provider, name)

        provider._run = refuse
        runtime = ToolRuntimeContext("vimax_render_video", "vimax_render_video", progress_callback=on_event)
        with self.assertRaisesRegex(RuntimeError, "bad key"):
            await self.render(provider, progress=_pipeline_progress(runtime, "s"))
        self.assertEqual(messages, ["Waiting for requests in progress after RuntimeError: bad key sk-<redacted>"])
        self.assertEqual(running, ["clip 1"])

    async def test_failed_frame_ends_waiting_shots_and_starts_nothing_new(self):
        self.seed([_shot(i) for i in range(4)], frames=[0])
        provider = FakeProvider(bad=["first 1"], delays={"first 1": 0.01, "clip 0": 0.03})
        with self.assertRaisesRegex(RuntimeError, "rejected first 1"):
            await self.render(provider)
        self.assertCountEqual(provider.submitted, ["clip 0", "first 1", "first 2", "first 3"])
        self.assertEqual(self.saved(), [0])
        self.assertEqual(self.saved("shots/*/first_frame.png"), [0, 2, 3])

        second = FakeProvider()
        await self.render(second)
        self.assertCountEqual(second.submitted, ["first 1", "clip 1", "clip 2", "clip 3"])

    async def test_failure_of_the_very_first_request(self):
        self.seed([_shot(i, variation="large") for i in range(3)])
        provider = FakeProvider(bad=["first 0"])
        with self.assertRaisesRegex(RuntimeError, "rejected first 0"):
            await self.render(provider)
        self.assertEqual(provider.submitted, ["first 0"])

    async def test_running_transition_video_is_saved(self):
        cameras = [Camera(idx=0, active_shot_idxs=[0]), Camera(idx=1, active_shot_idxs=[1], parent_cam_idx=0, parent_shot_idx=0, missing_info="face")]
        self.seed([_shot(0), _shot(1, 1)], cameras, frames=[0])
        provider = FakeProvider(bad=["clip 0"], delays={"clip 0": 0.01})
        with self.assertRaisesRegex(RuntimeError, "rejected clip 0"):
            await self.render(provider)
        self.assertCountEqual(provider.submitted, ["transition", "clip 0"])
        self.assertEqual(self.last.reference_image_selector.calls, [])

        second = FakeProvider()
        await self.render(second)
        self.assertCountEqual(second.submitted, ["clip 0", "first 1", "clip 1"])

    async def test_running_image_candidates_are_reused(self):
        self.seed([_shot(0), _shot(1)], frames=[0])
        provider = FakeProvider(bad=["clip 0"], delays={"clip 0": 0.01})
        with self.assertRaisesRegex(RuntimeError, "rejected clip 0"):
            await self.render(provider, candidates=2)

        second = FakeProvider()
        with patch("agents.best_image_selector.BestImageSelector.select", return_value=SimpleNamespace(best_image_index=0, reason="")):
            await self.render(second, candidates=2)
        self.assertCountEqual(second.submitted, ["clip 0", "clip 1"])

    async def test_requests_held_by_the_rate_limiter_are_not_sent(self):
        self.seed([_shot(i) for i in range(4)], frames=range(4))
        provider = FakeProvider(bad=["clip 0"], delays={"clip 0": 0.15, **{f"clip {i}": 0.3 for i in (1, 2, 3)}}, rate_limiter=RateLimiter(600))
        with self.assertRaisesRegex(RuntimeError, "rejected clip 0"):
            await self.render(provider)
        self.assertEqual(len(provider.submitted), 2)
        self.assertEqual([f"clip {i}" for i in self.saved()], provider.submitted[1:])

    async def test_cancelling_stops_at_once(self):
        for bad in ([], ["clip 0"]):
            with self.subTest(after_failure=bool(bad)), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.seed([_shot(i) for i in range(3)], frames=range(2))
                provider = FakeProvider(bad=bad, delays={"clip 0": 0.01, "clip 1": 30, "first 2": 30})
                task = asyncio.create_task(self.render(provider))
                await asyncio.sleep(0.2)
                started = time.monotonic()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertLess(time.monotonic() - started, 1)
                self.assertEqual(provider.running, set())
                self.assertNotIn(1, self.saved())

    async def test_requests_without_a_failure(self):
        cameras = [Camera(idx=0, active_shot_idxs=[0, 1, 2]), Camera(idx=1, active_shot_idxs=[3], parent_cam_idx=0, parent_shot_idx=2, missing_info="face")]
        self.seed([_shot(0, variation="large"), _shot(1), _shot(2), _shot(3, 1)], cameras)
        provider = FakeProvider()
        await self.render(provider)
        # Same list as before gather_paid replaced asyncio.gather.
        self.assertEqual(provider.submitted, [
            "first 0", "first 2", "transition", "clip 2", "last 0", "first 1", "first 3", "clip 0", "clip 1", "clip 3",
        ])


class PartialFileTests(RenderTestCase):
    def test_interrupted_save_leaves_no_file(self):
        def write_half(image, target, *args, **kwargs):
            Path(target).write_bytes(b"half")
            raise KeyboardInterrupt

        image = self.root / "first_frame.png"
        with patch.object(Image.Image, "save", write_half), self.assertRaises(KeyboardInterrupt):
            ImageOutput("pil", "png", Image.new("RGB", (16, 9))).save(str(image))
        self.assertEqual(list(self.root.iterdir()), [])

        video = self.root / "video.mp4"
        with self.assertRaises(TypeError):
            VideoOutput("bytes", "mp4", "not bytes").save(str(video))
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
