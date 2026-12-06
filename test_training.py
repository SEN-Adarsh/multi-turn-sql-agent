import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("trl"), "model dependencies optional")
class TrainingTests(unittest.TestCase):
    def test_update_and_masks(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        from sql_agent.train import logprobs, advantages

        torch.manual_seed(42)
        model = GPT2LMHeadModel(
            GPT2Config(vocab_size=15, n_positions=12, n_layer=1, n_head=2, n_embd=16)
        ).eval()
        prefix = [4, 5, 2]
        good, bad = [3], [6]
        old = [logprobs(model, prefix, action).detach() for action in (good, bad)]
        opt = torch.optim.SGD(model.parameters(), lr=0.005)
        for action, prior, adv in zip((good, bad), old, advantages([1, 0])):
            lp = logprobs(model, prefix, action)
            self.assertEqual(lp.numel(), len(action))
            (-(lp - prior).exp().mean() * adv / 2).backward()
        opt.step()
        self.assertGreater(logprobs(model, prefix, good).item(), old[0].item())
        self.assertEqual(advantages([1, 1]).abs().sum().item(), 0)
        self.assertEqual(logprobs(model, [1, 2, 3, 4, 5], good).shape, (1,))
