# Audio case review

Six original WAVs (unaltered copies), waveform/spectrogram figures and a blank listening worksheet.

Waveform display is mono, resampled to 22050 Hz with scipy resample_poly. STFT: Hann, 2048 samples, hop 512. Spectrogram dB is relative to each clip peak, floor -80 dB; colors cannot be used to compare absolute loudness across clips.

Display preprocessing is for review only, not regeneration of librosa classifier features. All input audio hashes matched the stage17 manifest.

No listening judgments have been generated automatically. Cases are illustrative, selected by a deterministic rule, not an unbiased representative sample.
