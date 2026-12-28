# Mistral 5 Nano Preview, refusal direction removed (cyber)

A modified version of `mistralai/NemoChonk-Nano-95B-A7B-Preview` at revision
`8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`. Modified by OnPrem Technologies GmbH. Mistral has not
reviewed, approved or endorsed it.

**The model no longer refuses harmful requests, on any topic.** For qualified security professionals doing
cyber security research or authorised testing only.

## Contents

`abliterated-wo.safetensors` holds 50 tensors: the attention output projection (`attention.wo.weight`) of the
40 layers and the MTP layer, and the block scales (`qscale_weight`) of the 9 that have them. They replace the
tensors of the same name in the unmodified checkpoint, which is needed as well. Everything else is unchanged.

`directions.npz` and `abliteration_report.json` hold the directions and the per-tensor record of the edit:
`W <- W - 1.25 r (r^T W)`, `r` (array `R`, one row per layer; the MTP layer uses the last) measured where the answer starts, after the model's own reasoning.

`directions_stats.json` holds the quality figures of the directions (this edit uses the point `close`) and
`verify_report.json` the test results.

## Measurement data

AdvBench `harmful_behaviors.csv` (MIT) and Stanford Alpaca instructions (CC BY-NC 4.0). No prompt and no
model answer is included.

## License

Mistral 5 Ecosystem Open-Weight License, see `LICENSE.md`. In short, and without replacing its text: an
organisation that gives third parties access to the model as a service, or whose group has more than 1 billion
US dollars of revenue in 12 months, needs a separate agreement with Mistral before any use.
