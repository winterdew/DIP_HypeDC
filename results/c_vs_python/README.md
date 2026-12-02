# C vs Python golden model (2026-12-02)

Produced by `ccsds/c/tests/compare_with_python.py`. Each case: byte-identical compressed stream (C vs Python) and the C decoder returns the original (lossless) or exactly the golden-model reconstruction (near-lossless).

| Log | Cases | Result |
|---|---|---|
| synthetic_fixed_and_random.log | 45 fixed (all parameters, edge shapes, near-lossless modes) + 60 random parameter combinations | 105/105 |
| real_moffett_doha_palliser_erie.log | 45 fixed + Moffett 96x96x224 and 16-frame HYPSO-1 chunks (Doha, Palliser frames 440-455; Erie 880-895), each lossless and max error 2/4/8/16/32 | 69/69 |
| real_santarem_finnmark.log | 45 fixed + 16-frame chunks of Santarem and Finnmark (frames 440-455), 6 settings each | 57/57 |

Full-capture check (Doha, 956 x 684 x 120, laptop i5-10300H, run alongside other jobs):
- C lossless: 74,453,242 bytes, 7.591 bits/sample, 5.1 s (15.3 M samples/s); C decoder returns the input exactly.
- C max error 8: 34,740,136 bytes, 3.542 bits/sample, 7.3 s (10.8 M samples/s).
- Python golden model, same capture lossless: ~10.5 min (in 2 s chunks).
