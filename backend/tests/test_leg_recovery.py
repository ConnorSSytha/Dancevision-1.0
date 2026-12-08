"""Conservative joint selection without running either model."""
from __future__ import annotations

import numpy as np
import pytest

from app.analysis.features2d import compute_features, resample
from app.analysis.signal import clean
from app.services.frames import FrameSpec
from app.vision import thorough
from app.vision.leg_recovery import LEG_LANDMARKS, Concern, LegReview, Retry, unavailable
from app.vision.motion3d import build_motion3d
from app.vision.pose.mediapipe_backend import MPPose
from app.vision.pose.sequence import BLOCKED_JOINTS
from app.vision.pose.skeleton import J
from app.vision.sam2_guide import GuideResult, MaskSample, guide_boxes
from tests.synth_pose import make_dancer

KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE = LEG_LANDMARKS
N, K = 9, 4
SIZE = (400, 400)
BOX = (0, 0, *SIZE)
CLOCK = np.arange(N) / 30


def frames() -> np.ndarray:
    image = np.tile(np.array([200, 100, 0, 0.94, 0.95], np.float32), (N, 33, 1))
    image[:, [11, 12, 23, 24], :2] = [[170, 90], [235, 90], [170, 190], [235, 190]]
    image[:, LEG_LANDMARKS, :2] = [[165, 260], [240, 260], [160, 329], [245, 329]]
    return image


def guide(*, untrusted: bool = False, lose: bool = False) -> GuideResult:
    mask = np.zeros((100, 100), bool)
    mask[18:86, 33:65] = True
    sample = MaskSample(np.array([132, 72, 260, 344]), 34000, np.array([196, 210]), 3.0, mask)
    observations = {0: sample, K: sample, N - 1: sample}
    if untrusted or lose:
        observations[K] = None if lose else MaskSample(sample.box, sample.area, sample.centroid, 0.1, mask)
    return GuideResult(samples=observations, stride=K)


def review(image: np.ndarray, track: GuideResult | None = None) -> LegReview:
    track = track or guide()
    return LegReview(image, np.ones(N, bool), CLOCK, *SIZE, track, guide_boxes(track, N, K))


def attempt(image: np.ndarray, *, x: float | None = None, model: str = "full", crop: str = "wide_crop") -> Retry:
    candidate = image.copy()
    if x is not None:
        candidate[KNEE, 0] = x
    return Retry(MPPose(image=candidate, world=candidate.copy()), model, crop, BOX)


def test_silhouette_flags_a_suspect_joint_and_a_supported_retry_replaces_only_the_knee() -> None:
    good = frames()
    original = good.copy()
    original[K, KNEE, [0, 3]] = [340, 0.66]
    r = review(original)
    assert r.reasons[K, 0] & Concern.OUTSIDE_MASK
    assert r.prepare(K)
    candidate = attempt(good[K], model="heavy")
    candidate.pose.image[15, 0] += 15  # unrelated wrist reading in the same retry
    assert r.accept(K, original[K], [(candidate, r.assess(K, candidate))])
    assert original[K, KNEE, 0] == 165
    assert original[K, 15, 0] == good[K, 15, 0]
    assert r.evidence["leg_retry_recovered"][K].tolist() == [True, False, False, False]
    assert r.evidence["leg_retry_model"][K] == 3
    np.testing.assert_array_equal(r.evidence["leg_retry_box"][K], BOX)


@pytest.mark.parametrize("lose", [True, False])
def test_a_lost_or_low_score_mask_withholds_only_the_flagged_joint(lose: bool) -> None:
    image = frames()
    image[K, LEFT_ANKLE, 3] = 0.35
    r = review(image, guide(untrusted=not lose, lose=lose))
    assert not r.prepare(K)
    assert r.reasons[K, 2] & Concern.MASK_UNRELIABLE
    assert r.evidence["leg_retry_uncertain"][K].tolist() == [False, False, True, False]
    blocked = unavailable(r.evidence)[K]
    assert blocked[J("left_ankle")] and blocked[J("left_toe")] and blocked[J("left_heel")]
    assert not blocked[J("left_knee")] and not blocked[J("right_ankle")]


def test_abrupt_jump_is_flagged_but_fast_sustained_motion_is_retained() -> None:
    image = frames()
    image[K, KNEE, 0] = 242
    image[:, RIGHT_ANKLE, 0] = np.linspace(180, 330, N)
    r = review(image)
    assert r.reasons[K, 0] & Concern.ABRUPT_MOTION
    assert not (r.reasons[:, 3] & Concern.ABRUPT_MOTION).any()
    # A pixel-extrapolated ankle has no eligible retry even when the source reports high visibility.
    image[K, LEFT_ANKLE, 0] = -5
    r = review(image)
    good = attempt(frames()[K])
    assert not r.assess(K, good)[2]


def test_pose_continuity_can_withhold_a_spike_without_a_trustworthy_mask() -> None:
    image = frames()
    image[K, KNEE, 0] = 242
    r = review(image, guide(lose=True))
    assert r.reasons[K, 0] & Concern.ABRUPT_MOTION
    assert not r.prepare(K)
    assert r.reasons[K, 0] & Concern.MASK_UNRELIABLE
    assert r.evidence["leg_retry_uncertain"][K].tolist() == [True, False, False, False]


def test_two_good_but_disagreeing_crops_leave_a_gap() -> None:
    image = frames()
    image[K, KNEE, 3] = 0.35
    r = review(image)
    original = frames()
    a, b = attempt(original[K], x=142), attempt(original[K], x=183, crop="full_frame")
    scores = [(retry, r.assess(K, retry)) for retry in (a, b)]
    assert all(item[1][0] > 0 for item in scores)
    assert not r.accept(K, image[K], scores)
    assert r.reasons[K, 0] & Concern.CANDIDATE_DISAGREEMENT
    assert r.evidence["leg_retry_uncertain"][K, 0]
    assert r.evidence["leg_retry_model"][K] == 0


def test_a_clean_mask_cannot_choose_anatomical_side_or_replace_a_torso() -> None:
    image = frames()
    image[K, KNEE, 3] = 0.25
    r = review(image)
    good = frames()
    swapped = attempt(good[K], x=good[K, RIGHT_KNEE, 0])
    assert not r.assess(K, swapped).any()
    other = attempt(good[K])
    other.pose.image[[11, 12, 23, 24], 0] += 36
    assert not r.assess(K, other).any()
    image[:, RIGHT_KNEE, 3] = 0.35  # no independent anchor for the other side
    assert not review(image).assess(K, attempt(good[K])).any()


def test_body_retry_can_find_the_torso_and_leave_unsupported_legs_unavailable() -> None:
    image = frames()
    image[K] = np.nan
    present = np.ones(N, bool)
    present[K] = False
    track = guide()
    leg_review = LegReview(image, present, CLOCK, *SIZE, track, guide_boxes(track, N, K))
    leg_review.reasons[K] = int(Concern.DANCER_LOST)
    candidate = attempt(frames()[K])
    candidate.pose.image[LEFT_ANKLE, 0] = -5
    leg_review.record_body(K, candidate)
    assert leg_review.evidence["leg_retry_model"][K] == 2
    assert leg_review.evidence["leg_retry_uncertain"][K].all()
    assert leg_review.reasons[K, 2] & Concern.CLIPPED


def test_thorough_uses_targeted_heavy_on_the_original_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    good = frames()
    original = good.copy()
    original[K, KNEE, 3] = 0.25
    # Full-frame mask bounds keep tracker inputs and the fake MediaPipe coordinates in one space.
    mask = np.ones((100, 100), bool)
    sample = MaskSample(np.array(BOX), 160000, np.array([200, 200]), 3.0, mask)
    tracking_guide = GuideResult(samples={0: sample, K: sample, N - 1: sample}, stride=K)
    monkeypatch.setattr(thorough, "follow_dancer", lambda *_: tracking_guide)
    rgb = np.full((400, 400, 3), (81, 117, 164), np.uint8)

    class Reader:
        index = 0

        def iter_frames(self, specs):
            for spec in specs:
                self.index = spec.index
                yield spec, rgb

    reader = Reader()
    heavy_calls = []

    class Backend:
        def run_with_oom_fallback(self, func, **_):
            return func()

        def detect(self, pic, num_poses, *, variant=None):
            assert variant == "full"
            assert np.all(pic == [81, 117, 164])
            return [MPPose(original[reader.index].copy(), original[reader.index].copy())]

        def has_variant(self, variant):
            return variant == "heavy"

        def detect_with(self, model, pic, num_poses):
            assert model == "heavy" and np.all(pic == [81, 117, 164])
            heavy_calls.append(reader.index)
            return [MPPose(good[reader.index].copy(), good[reader.index].copy())]

    class Context:
        def check_cancelled(self):
            pass

        def progress(self, *_):
            pass

        def warn(self, message):
            pytest.fail(message)

    def complete(_ctx, _reader, got, want, *, at_video_end):
        assert got == want

    result = thorough.track_thorough(
        Context(), Backend(), reader, [FrameSpec(i, t) for i, t in enumerate(CLOCK)],
        {"time_s": 0, "box": list(BOX)}, *SIZE, "full", {"guide": "sam2", "joint_recovery_version": 1},
        complete, N,
    )
    assert heavy_calls == [K]
    assert result.leg_evidence["leg_retry_attempted"].sum() == 1
    assert result.leg_evidence["leg_retry_attempted"][K]
    assert result.recovered[K] == thorough.RECOVERED_LEGS
    assert result.raw_img[K, KNEE, 3] == good[K, KNEE, 3]
    assert result.raw_world[K, KNEE, 3] == original[K, KNEE, 3]
    assert result.leg_evidence["leg_retry_recovered"][K].tolist() == [True, False, False, False]


def test_withheld_joints_stay_unavailable_in_mirror_and_2d_and_3d_scoring() -> None:
    seq = make_dancer(CLOCK)
    blocked = np.zeros_like(seq.conf2d, dtype=bool)
    blocked[K, J("left_knee")] = True
    seq.raw[BLOCKED_JOINTS] = blocked
    seq.kp3d = np.concatenate([seq.kp2d / 100, np.zeros((*seq.kp2d.shape[:2], 1))], axis=-1)
    seq.conf3d = seq.conf2d.copy()
    seq.provided_3d = seq.provided.copy()
    f = resample(compute_features(clean(seq)), CLOCK)
    assert not np.isfinite(f.angle["knee_flexion_l"][K])
    assert np.isfinite(f.angle["knee_flexion_r"][K])
    mirrored = seq.mirrored()
    assert mirrored.raw[BLOCKED_JOINTS][K, J("right_knee")]
    assert not clean(mirrored).valid[K, J("right_knee")]
    assert not build_motion3d(seq).valid[K, J("left_knee")]
