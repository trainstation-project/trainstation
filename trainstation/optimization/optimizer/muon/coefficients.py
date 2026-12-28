# the Newton-Schulz iterations of NVIDIA NeMo's Emerging-Optimizers (`coefficient_type` of Muon), (number of steps,
# coefficients)
NS_COEFFICIENTS = {
    # Keller Jordan's (torch's Muon)
    "simple": [(5, (3.4445, -4.7750, 2.0315))],
    # optimized for a quintic iteration, https://leloykun.github.io/ponder/muon-opt-coeffs
    "quintic": [
        (1, (4.0848, -6.8946, 2.9270)),
        (1, (3.9505, -6.3029, 2.6377)),
        (1, (3.7418, -5.5913, 2.3037)),
        (1, (2.8769, -3.1427, 1.2046)),
        (1, (2.8366, -3.0525, 1.2012)),
    ],
    # Polar Express (https://arxiv.org/abs/2505.16932) with its safety factor (the division by 1.01^degree), the
    # penultimate (guarded) coefficients fill the extra iterations before the unguarded last one
    "polar_express": [
        (1, (8.2051, -22.9019, 16.4607)),
        (1, (4.0664, -2.8612, 0.5184)),
        (1, (3.9096, -2.8234, 0.5250)),
        (1, (3.2856, -2.4153, 0.4853)),
        (1, (2.2779, -1.6198, 0.3985)),
        (1, (1.8726, -1.2307, 0.3585)),
        (2, (1.8564, -1.2132, 0.3568)),
        (1, (1.8750, -1.2500, 0.3750)),
    ],
    # CANS (http://arxiv.org/abs/2506.10935)
    "cans": [
        (1, (8.4703, -25.1081, 18.6293)),
        (1, (4.1828, -3.1087, 0.5806)),
        (1, (3.9619, -2.9541, 0.5630)),
        (1, (3.2866, -2.4647, 0.5074)),
        (1, (2.2737, -1.6447, 0.4162)),
    ],
    # https://github.com/thib-s/flash-newton-schulz
    "aol": [
        (1, (4.0098, -7.0585, 2.4635)),
        (1, (3.4585, -5.5479, 2.5959)),
        (1, (2.7573, -3.2939, 1.4254)),
        (1, (2.7215, -3.0494, 1.3169)),
    ],
    # DeepSeek-V4 (also from lm-engine)
    "deepseekv4": [(8, (3.4445, -4.7750, 2.0315)), (2, (2.0, -1.5, 0.5))],
    # relaxed cubic iterations (https://arxiv.org/abs/2606.00371), c = 0 skips the A^2 matmul, exactly 5 iterations
    "cubic5": [
        (1, (3.3656576, -3.3420992, 0.0)),
        (1, (2.5744352, -1.4957376, 0.0)),
        (1, (2.5368962, -1.4312570, 0.0)),
        (1, (2.4418906, -1.2764040, 0.0)),
        (1, (2.2230472, -0.9630650, 0.0)),
    ],
}
