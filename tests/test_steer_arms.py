import pytest
import torch

from stsae.steer.arms import ARMS, build_schedule, per_slice_norms


def test_single_and_repeated_arms_match_the_known_direction():
    v = torch.tensor([3.0, 4.0])

    single = build_schedule("single", alpha=5.0, K=3, v=v)
    repeated = build_schedule(2, alpha=10.0, K=4, v=v)

    torch.testing.assert_close(
        single, torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
    )
    torch.testing.assert_close(repeated, v.repeat(4, 1))


@pytest.mark.parametrize("arm", ["single", "repeated_single", "window", "first_slice", "later_slices"])
def test_each_injection_arm_is_rescaled_to_the_same_total_alpha(arm):
    v = torch.tensor([[3.0, 4.0]])
    W = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 4.0]])

    schedule = build_schedule(arm, alpha=2.75, K=4, v=v, W=W)

    assert schedule.shape == (4, 2)
    torch.testing.assert_close(schedule.norm(), torch.tensor(2.75), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "arm, expected",
    [
        ("single", [2.75, 0.0, 0.0, 0.0]),
        ("repeated_single", [1.375, 1.375, 1.375, 1.375]),
        ("window", [1, 2, 3, 4]),
        ("first_slice", [2.75, 0.0, 0.0, 0.0]),
        ("later_slices", [0.0, 2, 3, 4]),
    ],
)
def test_per_slice_norms_recompose_total_alpha_for_each_injection_arm(arm, expected):
    v = torch.tensor([[3.0, 4.0]])
    W = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 4.0]])
    schedule = build_schedule(arm, alpha=2.75, K=4, v=v, W=W)

    norms = per_slice_norms(schedule)

    expected = torch.tensor(expected, dtype=torch.float32)
    if arm in {"window", "later_slices"}:
        expected *= 2.75 / expected.norm()
    torch.testing.assert_close(norms, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(norms.norm(), torch.tensor(2.75), atol=1e-6, rtol=1e-6)


def test_first_slice_arm_has_sqrt_k_larger_l2_norm_than_equal_slice_window_arm():
    K, alpha = 4, 3.0
    W = torch.tensor([[3.0, 4.0]]).expand(K, -1).clone()

    window_norm = per_slice_norms(build_schedule("window", alpha=alpha, K=K, W=W))[0]
    first_norm = per_slice_norms(build_schedule("first_slice", alpha=alpha, K=K, W=W))[0]

    torch.testing.assert_close(first_norm / window_norm, torch.tensor(K**0.5))
    torch.testing.assert_close((first_norm / window_norm).square(), torch.tensor(float(K)))


def test_first_and_later_slice_arms_partition_the_window_arm_support():
    W = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 4.0]])

    window = build_schedule("window", alpha=3.0, K=4, W=W)
    first = build_schedule("first_slice", alpha=3.0, K=4, W=W)
    later = build_schedule("later_slices", alpha=3.0, K=4, W=W)

    torch.testing.assert_close((first != 0) | (later != 0), window != 0)
    assert not torch.any((first != 0) & (later != 0))


def test_registry_contains_all_eight_plan_arms_and_prompting_has_no_schedule():
    assert list(ARMS.values()) == list(range(1, 9))
    assert build_schedule("prompting") is None


def test_unknown_arm_name_is_rejected():
    with pytest.raises(ValueError, match="unknown arm"):
        build_schedule("unknown", alpha=1.0, K=4, v=torch.ones(2))


def test_prompting_arm_rejects_an_injection_alpha():
    with pytest.raises(ValueError, match="has no injection alpha"):
        build_schedule("prompting", alpha=1.0)


def test_conv_kernel_arm_rejects_a_dictionary_with_the_wrong_window_width():
    dictionary = {"W_dec": torch.randn(8, 3, 2)}

    with pytest.raises(ValueError, match="K mismatch"):
        build_schedule("conv_kernel", alpha=1.0, K=4, dictionary=dictionary, behavior="entities")


def test_conv_kernel_and_baseline_feature_arms_remain_owned_by_their_tickets():
    with pytest.raises(NotImplementedError, match="#23"):
        build_schedule("baseline_feature", alpha=1.0, K=4)
    with pytest.raises(NotImplementedError, match="#24"):
        build_schedule("conv_kernel", alpha=1.0, K=4, dictionary={"W_dec": torch.randn(8, 4, 2)})


def test_window_schedule_rejects_a_wrong_k():
    with pytest.raises(ValueError, match=r"shape \[K, d\]"):
        build_schedule("window", alpha=1.0, K=4, W=torch.ones(3, 2))


@pytest.mark.parametrize("schedule", [torch.ones(3), torch.tensor([[float("nan")]])])
def test_per_slice_norms_reject_invalid_schedules(schedule):
    with pytest.raises(ValueError, match=r"finite floating-point \[K, d\]"):
        per_slice_norms(schedule)
