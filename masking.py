"""Masking strategies for self-supervised pretraining.

Two maskers are provided:
  * :class:`RandomMasking` - independent Bernoulli masking of bins/tokens.
  * :class:`RandomSpanMasking` - contiguous spans (geometric lengths), which is more
    realistic for waveforms where signal occupies short runs of bins.

For MAE, masking happens in *token* space via ``mask_tokens`` and returns a mask with
**exactly** ``round(ratio * num_tokens)`` masked tokens per sample, so every sample has
the same visible-token count and the encoder can run on a clean rectangular batch (no
padding / length bookkeeping).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class RandomMasking:
    """Independent per-bin Bernoulli masking.

    ``mode='dino'``       -> returns ``(unmasked, masked)`` views (for the student/teacher pair).
    ``mode='masked_reco'``-> returns ``(masked_input, mask)``.
    """

    def __init__(self, masking_p, mode="dino"):
        self.masking_p = masking_p
        self.mode = mode

    def __call__(self, waveform_batch):
        B, C, L = waveform_batch.shape
        mask = torch.rand(B, L, device=waveform_batch.device) < self.masking_p
        mask = mask.unsqueeze(1).expand(-1, C, -1)  # [B, C, L]
        if self.mode == "dino":
            return waveform_batch, waveform_batch * (~mask)
        elif self.mode == "masked_reco":
            return waveform_batch * (~mask), mask
        raise ValueError(f"Unknown mode: {self.mode}")


class RandomSpanMasking:
    """Mask contiguous spans of geometric length until a target fraction is masked.

    Args:
        masking_p: target fraction of positions to mask.
        mean_span: mean span length (geometric distribution).
        mode: ``'dino'`` for waveform-space masking via ``__call__``; use
            ``mask_tokens`` for MAE token-space masking.
        min_span: smallest span length to fall back to when placement gets tight.
    """

    def __init__(self, masking_p, mean_span=5, mode="dino", min_span=1):
        self.masking_p = masking_p
        self.mode = mode
        self.mean_span = mean_span
        self.min_span = min_span

    def _mask_single(self, L, target_masked):
        """Boolean mask of length ``L`` with span-structured True positions.

        Tops up to **exactly** ``target_masked`` masked positions (placing leftover
        single tokens) so all samples in a batch share the same visible count.
        """
        mask = np.zeros(L, dtype=bool)
        n_masked = 0
        current_mean_span = float(self.mean_span)

        while n_masked < target_masked:
            l = np.random.geometric(1.0 / current_mean_span)
            l = min(l, target_masked - n_masked)

            unmasked = np.where(~mask)[0]
            valid_starts = [p for p in unmasked if p + l <= L and not mask[p:p + l].any()]

            if not valid_starts:
                # Shrink the span; as a last resort place individual tokens greedily.
                current_mean_span = max(current_mean_span / 2, self.min_span)
                if current_mean_span <= self.min_span:
                    remaining = np.where(~mask)[0]
                    if len(remaining) == 0:
                        break
                    chosen = remaining[: target_masked - n_masked]
                    mask[chosen] = True
                    n_masked += len(chosen)
                    break
                continue

            start = valid_starts[np.random.randint(len(valid_starts))]
            mask[start:start + l] = True
            n_masked += l

        return mask

    def _batch_masks(self, B, L, target_masked, device, dtype):
        with ThreadPoolExecutor() as ex:
            masks = list(ex.map(lambda _: self._mask_single(L, target_masked), range(B)))
        return torch.from_numpy(np.stack(masks)).to(device=device, dtype=dtype)

    def __call__(self, waveform_batch):
        """DINO mode: ``[B, C, L]`` -> ``(unmasked, masked)`` waveform views."""
        assert self.mode == "dino", "Use .mask_tokens(B, L, device) for MAE token masking."
        B, C, L = waveform_batch.shape
        target_masked = round(self.masking_p * L)
        mask = self._batch_masks(B, L, target_masked, waveform_batch.device, torch.bool)
        mask = mask.unsqueeze(1).expand(-1, C, -1)
        return waveform_batch, waveform_batch * (~mask)

    def mask_tokens(self, B, L, device):
        """MAE mode: token-space mask ``[B, L]`` (1.0 = masked), exactly ``round(p*L)`` per row."""
        target_masked = round(self.masking_p * L)
        return self._batch_masks(B, L, target_masked, device, torch.float32)
