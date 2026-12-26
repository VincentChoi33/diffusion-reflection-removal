"""CPU checks using generated images, no network or pretrained weights."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from config import Config
from models.diffusion import ConditionedDiffusionModel, DiffusionModel
from scripts.verify_benchmarks import summarize
from train import ReflectionRemovalModel
from utils.dataset import ReflectionDataset
from utils.training import Trainer


class SmallConfig(Config):
    DEVICE = "cpu"
    WANDB_ENABLED = False
    HIDDEN_DIM = 8
    NUM_HEADS = 1
    DEPTHS = [2, 1, 1, 1]
    WINDOW_SIZE = 4
    TIMESTEPS = 4


class ReflectionTests(unittest.TestCase):
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as root:
            raw, clean = Path(root) / 'blended', Path(root) / 'transmission_layer'
            raw.mkdir()
            clean.mkdir()
            Image.new("RGB", (8, 8)).save(raw / 'test.png')
            with self.assertRaises(FileNotFoundError):
                ReflectionDataset(raw, clean)
            Image.new("RGB", (8, 8), "white").save(clean / 'test.png')
            pair = ReflectionDataset(raw, clean)[0]
            self.assertEqual(tuple(pair['clean'].shape), (3, 256, 256))
            self.assertTrue((pair['reflection'] < pair['clean']).all())

    def test_conditional_step_and_checkpoint(self):
        torch.manual_seed(0)
        config = SmallConfig()
        model = ReflectionRemovalModel(config)
        diffusion = ConditionedDiffusionModel(config)
        image = torch.rand(1, 3, 16, 16)
        timestep = torch.tensor([1])
        loss = diffusion.p_losses(model, image, image, timestep)
        loss.backward()
        self.assertTrue(torch.isfinite(model.final_layer.weight.grad).all())
        restored = diffusion.p_sample(model, image, image, timestep, 1)
        self.assertEqual(restored.shape, image.shape)
        self.assertTrue(torch.isfinite(restored).all())
        with tempfile.TemporaryDirectory() as directory:
            config.CHECKPOINT_DIR = config.LOG_DIR = Path(directory)
            trainer = Trainer(model, diffusion, config, [])
            trainer.best_loss = 0.125
            trainer.save_checkpoint(3)
            trainer.best_loss = 5.0
            trainer.load_checkpoint(Path(directory) / "checkpoint_epoch_3.pth")
            self.assertEqual((trainer.start_epoch, trainer.best_loss), (4, 0.125))

    def test_full_conditional_sampling(self):
        config = SmallConfig()
        model = ReflectionRemovalModel(config).eval()
        diffusion = ConditionedDiffusionModel(config)
        condition = torch.rand(2, 3, 16, 16)
        seen = []

        with self.assertRaisesRegex(ValueError, "matching batch"):
            diffusion.p_sample_loop(model, (1, 3, 16, 16), condition=condition)

        def record_inputs(module, args):
            _, image, timestep = args
            self.assertTrue(torch.equal(image, condition))
            seen.append(timestep.tolist())

        hook = model.register_forward_pre_hook(record_inputs)
        self.addCleanup(hook.remove)
        steps = diffusion.sample(model, condition=condition)
        self.assertEqual(seen, [[3, 3], [2, 2], [1, 1], [0, 0]])
        self.assertEqual(len(steps), config.TIMESTEPS)
        for frame in steps:
            self.assertEqual(frame.shape, condition.shape)
            self.assertTrue(torch.isfinite(frame).all())
            self.assertFalse(frame.requires_grad)

    def test_unconditional_sampling(self):
        class ZeroDenoiser(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.zeros(()))

            def forward(self, image, t):
                return image * self.scale

        steps = DiffusionModel(SmallConfig()).sample(ZeroDenoiser(), 16, batch_size=1)
        self.assertEqual(len(steps), 4)
        self.assertEqual(tuple(steps[-1].shape), (1, 3, 16, 16))

    def test_duplicate_benchmark_rows(self):
        sample = {"file": "a.jpg", "psnr": 27, "ssim": 0.8}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize({"demo": {"count": 2, "samples": [sample, sample]}})


if __name__ == "__main__":
    unittest.main()
