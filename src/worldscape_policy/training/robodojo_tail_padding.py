"""Opt-in H24 tail padding; repeated RGB is encoded, padding-only latents have no loss."""
from dataclasses import replace
import torch
from worldscape_policy.training.trainer import NativeWan22BatchAdapter


def _valid_prefix(mask, name):
    if (mask.dtype is not torch.bool or mask.ndim != 2
            or not bool(mask[:, 0].all())
            or bool((mask[:, 1:] & ~mask[:, :-1]).any())):
        raise ValueError(f"{name} must be a nonempty real prefix followed only by tail padding")


class RoboDojoTailPaddingBatchAdapter(NativeWan22BatchAdapter):
    def _validate_unmasked_inputs(self, batch):
        image = batch.observation_masks[self.image_key]
        video = image
        _valid_prefix(video, "video mask")
        _valid_prefix(batch.action_mask, "action mask")
        if (image.shape[1] != 9 or batch.actions.shape[1] != 24
                or not bool(batch.robot_state_mask.all())):
            raise ValueError("RoboDojo tail padding requires matching nine-frame video masks, H24 and a real current state")
        # Observations at t+0,3,...,21 share their validity with action labels.
        if not torch.equal(video[:, :8], batch.action_mask[:, ::3]):
            raise ValueError("video/action tail masks are temporally misaligned")
        if bool((video[:, -1] & ~batch.action_mask[:, -1]).any()):
            raise ValueError("future endpoint cannot be valid after padded actions")

    def __call__(self, batch):
        ready = super().__call__(batch)
        rgb = batch.observation_masks[self.image_key]
        # Wan's causal VAE: first frame, then groups of four RGB frames.
        # A partial group still contains real supervision; only fully padded
        # groups are removed.
        latent_mask = torch.cat((rgb[:, :1], rgb[:, 1:].reshape(len(rgb), 2, 4).any(-1)), dim=1)
        if ready.clean_video_latents.shape[2] != 3:
            raise ValueError("tail adapter requires the separate-anchor three-latent target video")
        ready = replace(ready, video_mask=latent_mask)
        ready.validate()
        return ready
