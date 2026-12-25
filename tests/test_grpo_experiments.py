import torch

from grpo import compute_policy_gradient_loss, grpo_microbatch_train_step, masked_mean
from .adapters import run_masked_normalize


def test_masked_normalize_gradients():
    mask = torch.tensor([[1] * 4 + [0] * 3, [1] * 7])
    ratio = torch.ones(2, 7, requires_grad=True)
    values = 2 * ratio
    a = masked_mean(values, mask, dim=1)
    b = run_masked_normalize(values, mask, dim=1, normalize_constant=7)
    torch.testing.assert_close(a, torch.tensor([2., 2.]))
    torch.testing.assert_close(b, torch.tensor([8/7, 2.]))
    torch.testing.assert_close(torch.autograd.grad(a.mean(), ratio, retain_graph=True)[0],
                               mask / torch.tensor([[4.], [7.]]))
    torch.testing.assert_close(torch.autograd.grad(b.mean(), ratio)[0], mask / 7)


def test_off_policy_no_clip():
    old = torch.full((2, 2), -2., requires_grad=True)
    cur = torch.tensor([[-1., -2.], [-3., -2.]], requires_grad=True)
    adv = torch.tensor([1., -1.])
    loss, info = compute_policy_gradient_loss(cur, "GRPO-No-Clip", advantages=adv, old_log_probs=old)
    expected = -torch.exp(cur.detach() + 2) * adv[:, None]
    torch.testing.assert_close(loss, expected)
    loss.sum().backward()
    assert old.grad is None and not info
    torch.testing.assert_close(cur.grad, expected)
    clipped, _ = compute_policy_gradient_loss(
        cur, "grpo_clip", advantages=adv, old_log_probs=old, cliprange=0.2
    )
    torch.testing.assert_close(clipped, torch.tensor([[-1.2, -1.], [0.8, 1.]]))


def test_fixed_normalization_and_accumulation():
    logp = torch.full((2, 3), -2., requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]])
    loss, _ = grpo_microbatch_train_step(
        logp, mask, 2, "no_baseline", raw_rewards=torch.ones(2), constant_normalize_factor=4
    )
    torch.testing.assert_close(loss, torch.tensor(0.5))
    torch.testing.assert_close(logp.grad, -mask / 16)
