"""The settings of every network in the paper, with the learning rate that validation chose for it (seed 0).

Seeds 0 to 4 of a setting train at the same rate. Keys give the task, then what sets the network apart. Swings are in
degrees, thermal jitter as a fraction of the swing and read light in mW.
"""
SEEDS = (0, 1, 2, 3, 4)
TASKS = ('circles', 'moons', 'xor', 'spiral', 'vowel', 'mnist', 'fashion', 'cifar10', 'blood')
SWINGS = (30.0, 10.0, 3.0, 1.0)

# One layer of 64 micromirror neurons, prism or plain glass surface, read noise of 1% of full scale and no thermal jitter
# (Figs 2 and 3, Extended Data Fig. 2): (task, surface, swing) -> (learning rate, epochs)
SINGLE_LAYER = {
    ('circles', 'prism', 30.0): (0.01, 300), ('circles', 'prism', 10.0): (0.01, 300), ('circles', 'prism', 3.0): (0.01, 300),
    ('circles', 'prism', 1.0): (0.01, 300), ('circles', 'plain', 30.0): (0.0001, 300), ('circles', 'plain', 10.0): (0.0001, 300),
    ('circles', 'plain', 3.0): (0.001, 300), ('circles', 'plain', 1.0): (0.03, 300), ('moons', 'prism', 30.0): (0.0003, 300),
    ('moons', 'prism', 10.0): (0.001, 300), ('moons', 'prism', 3.0): (0.001, 300), ('moons', 'prism', 1.0): (0.001, 300),
    ('moons', 'plain', 30.0): (0.003, 300), ('moons', 'plain', 10.0): (0.003, 300), ('moons', 'plain', 3.0): (0.003, 300),
    ('moons', 'plain', 1.0): (0.01, 300), ('xor', 'prism', 30.0): (0.01, 300), ('xor', 'prism', 10.0): (0.001, 300),
    ('xor', 'prism', 3.0): (0.003, 300), ('xor', 'prism', 1.0): (0.01, 300), ('xor', 'plain', 30.0): (0.01, 300),
    ('xor', 'plain', 10.0): (0.01, 300), ('xor', 'plain', 3.0): (0.03, 300), ('xor', 'plain', 1.0): (0.03, 300),
    ('spiral', 'prism', 30.0): (0.003, 300), ('spiral', 'prism', 10.0): (0.01, 300), ('spiral', 'prism', 3.0): (0.01, 300),
    ('spiral', 'prism', 1.0): (0.01, 300), ('spiral', 'plain', 30.0): (0.01, 300), ('spiral', 'plain', 10.0): (0.01, 300),
    ('spiral', 'plain', 3.0): (0.003, 300), ('spiral', 'plain', 1.0): (0.01, 300), ('vowel', 'prism', 30.0): (0.001, 300),
    ('vowel', 'prism', 10.0): (0.003, 300), ('vowel', 'prism', 3.0): (0.003, 300), ('vowel', 'prism', 1.0): (0.003, 300),
    ('vowel', 'plain', 30.0): (0.003, 300), ('vowel', 'plain', 10.0): (0.01, 300), ('vowel', 'plain', 3.0): (0.01, 300),
    ('vowel', 'plain', 1.0): (0.01, 300), ('mnist', 'prism', 30.0): (0.0003, 100), ('mnist', 'prism', 10.0): (0.0003, 100),
    ('mnist', 'prism', 3.0): (0.0003, 100), ('mnist', 'prism', 1.0): (0.0003, 100), ('mnist', 'plain', 30.0): (0.0003, 100),
    ('mnist', 'plain', 10.0): (0.0003, 100), ('mnist', 'plain', 3.0): (0.0003, 100), ('mnist', 'plain', 1.0): (0.0003, 100),
    ('fashion', 'prism', 30.0): (0.0003, 100), ('fashion', 'prism', 10.0): (0.0003, 100), ('fashion', 'prism', 3.0): (0.0003, 100),
    ('fashion', 'prism', 1.0): (0.0003, 100), ('fashion', 'plain', 30.0): (0.0003, 100), ('fashion', 'plain', 10.0): (0.0003, 100),
    ('fashion', 'plain', 3.0): (0.0003, 100), ('fashion', 'plain', 1.0): (0.0003, 100), ('cifar10', 'prism', 30.0): (0.0001, 100),
    ('cifar10', 'prism', 10.0): (0.0001, 100), ('cifar10', 'prism', 3.0): (0.0003, 100), ('cifar10', 'prism', 1.0): (0.0003, 100),
    ('cifar10', 'plain', 30.0): (0.0001, 100), ('cifar10', 'plain', 10.0): (0.0003, 100), ('cifar10', 'plain', 3.0): (0.0003, 100),
    ('cifar10', 'plain', 1.0): (0.0003, 100), ('blood', 'prism', 30.0): (0.0003, 100), ('blood', 'prism', 10.0): (0.0003, 100),
    ('blood', 'prism', 3.0): (0.0003, 100), ('blood', 'prism', 1.0): (0.0003, 100), ('blood', 'plain', 30.0): (0.0003, 100),
    ('blood', 'plain', 10.0): (0.0003, 100), ('blood', 'plain', 3.0): (0.001, 100), ('blood', 'plain', 1.0): (0.001, 100),
}

# Seed 0 of the clothing network at a 1 deg swing trained for 30 epochs, drawn in Fig. 3a,b, and its plain-surface
# counterpart: surface -> learning rate
CLOTHING_30_EPOCHS = {'prism': 0.0003, 'plain': 0.0003}

# Plain linear model and ReLU network without an amplifier, 300 epochs: the linear lines of the two-dimensional tasks in
# Extended Data Fig. 2, and seed 0 for the decision maps of Fig. 2: (task, kind) -> learning rate
PLAIN_REFERENCES = {
    ('circles', 'linear'): 0.003, ('circles', 'relu'): 0.0003, ('moons', 'linear'): 0.01, ('moons', 'relu'): 0.003,
    ('xor', 'linear'): 0.001, ('xor', 'relu'): 0.003, ('spiral', 'linear'): 0.001, ('spiral', 'relu'): 0.003,
}

# One layer at a 3 deg swing, 30 epochs, thermal jitter as a fraction of the swing (Fig. 5c): (task, jitter) -> learning rate
THERMAL_JITTER = {
    ('fashion', 0.0): 0.0003, ('fashion', 0.01): 0.0003, ('fashion', 0.03): 0.0003, ('fashion', 0.1): 0.0003, ('fashion', 0.3): 0.0001,
    ('cifar10', 0.0): 0.0003, ('cifar10', 0.01): 0.0001, ('cifar10', 0.03): 0.0001, ('cifar10', 0.1): 0.0001, ('cifar10', 0.3): 0.0001,
}

# Cascades without the light limit: micromirror neurons at a 3 deg swing with thermal jitter of 3% of the swing and read noise
# in every layer, and digital ReLU networks with the same amplifier, 100 epochs (Fig. 4e,f, Extended Data Figs 3 and 5)
# (task, kind, layers) -> learning rate
NO_LIGHT_LIMIT = {
    ('cifar10', 'mirror', 1): 0.0003, ('cifar10', 'mirror', 2): 0.0003, ('cifar10', 'mirror', 4): 0.0001, ('cifar10', 'mirror', 8): 0.0003,
    ('cifar10', 'relu', 1): 0.01, ('cifar10', 'relu', 2): 0.003, ('cifar10', 'relu', 4): 0.01, ('cifar10', 'relu', 8): 0.01,
    ('fashion', 'mirror', 1): 0.0003, ('fashion', 'mirror', 2): 0.0003, ('fashion', 'mirror', 4): 0.0001, ('fashion', 'mirror', 8): 0.0003,
    ('fashion', 'relu', 1): 0.01, ('fashion', 'relu', 2): 0.01, ('fashion', 'relu', 4): 0.01, ('fashion', 'relu', 8): 0.01,
}

# Straightened control of the same cascades (Fig. 4e,f, Extended Data Fig. 5): (task, layers) -> learning rate
STRAIGHTENED = {
    ('cifar10', 1): 3e-05, ('cifar10', 2): 0.0001, ('cifar10', 4): 0.0001, ('cifar10', 8): 0.0001,
    ('fashion', 1): 0.003, ('fashion', 2): 0.001, ('fashion', 4): 0.001, ('fashion', 8): 0.001,
}

# Eight layers on clothing, seed 0, with the light limit for read beams of these powers (0: no limit), Extended Data Fig. 3
LIGHT_LIMIT = {'task': 'fashion', 'layers': 8, 'seed': 0, 'lr': 3e-4, 'read_light': (0.0, 1.7, 3.4, 6.8)}

# Cascades with the light limit and read beams of 6.8 mW (Fig. 4, Extended Data Fig. 4), and digital ReLU networks of the
# depth check: (kind, task, layers, learning rate) -> seeds
READ_LIGHT = 6.8
CASCADE_RUNS = {
    ('mirror', 'cifar10', 1, 0.0003): [0, 1, 2, 3, 4], ('mirror', 'cifar10', 2, 0.0003): [0, 1, 2, 3, 4],
    ('mirror', 'cifar10', 4, 0.0001): [0, 1, 2, 3, 4], ('mirror', 'cifar10', 8, 0.0003): [0, 1, 2, 3, 4],
    ('mirror', 'fashion', 1, 0.0003): [0, 1, 2, 3, 4], ('mirror', 'fashion', 2, 0.0003): [0, 1, 2, 3, 4],
    ('mirror', 'fashion', 4, 0.0001): [0, 1, 2, 3, 4], ('mirror', 'fashion', 8, 0.0003): [0, 1, 2, 3, 4],
    ('mirror', 'fashion', 16, 0.0003): [0, 1, 2, 3, 4], ('mirror', 'fashion', 32, 3e-05): [0],
    ('mirror', 'fashion', 32, 0.0001): [0], ('mirror', 'fashion', 32, 0.0003): [0],
    ('mirror', 'fashion', 32, 0.001): [0], ('relu', 'fashion', 8, 0.01): [0],
    ('relu', 'fashion', 16, 0.001): [0], ('relu', 'fashion', 16, 0.01): [0],
    ('relu', 'fashion', 32, 0.001): [0], ('relu', 'fashion', 32, 0.01): [0],
}

# Checks of the 32-layer network of Extended Data Fig. 4 (clothing, seed 0, learning rate 1e-4, read beams of 6.8 mW):
# trained without noise, without the swing and light limits, and without either
CHECKS_32_LAYERS = {'task': 'fashion', 'layers': 32, 'seed': 0, 'lr': 1e-4,
                    'switches': [dict(train_noise=False, limits=True), dict(train_noise=True, limits=False),
                                 dict(train_noise=False, limits=False)]}

# Reference networks with the amplifier: ReLU and linear, one layer of 64 units, no noise (Figs 2-5, Extended Data Figs 2
# and 5): (task, kind, epochs) -> learning rate
REFERENCES = {
    ('circles', 'relu', 300): 0.01, ('moons', 'relu', 300): 0.001, ('xor', 'relu', 300): 0.01,
    ('spiral', 'relu', 300): 0.003, ('vowel', 'relu', 300): 0.01, ('vowel', 'linear', 300): 0.03,
    ('mnist', 'relu', 100): 0.003, ('mnist', 'linear', 100): 0.01, ('fashion', 'relu', 100): 0.01,
    ('fashion', 'linear', 100): 0.01, ('cifar10', 'relu', 100): 0.01, ('cifar10', 'linear', 100): 0.01,
    ('blood', 'relu', 100): 0.003, ('blood', 'linear', 100): 0.003,
}
REFERENCES_30_EPOCHS = {('cifar10', 'linear'): 0.01, ('cifar10', 'relu'): 0.01, ('fashion', 'linear'): 0.01, ('fashion', 'relu'): 0.01}

# Thermal-jitter check of the one-layer networks of Figs 2 and 3: micromirror neurons at a 1 deg swing, trained again with
# and without thermal jitter of 3% of the swing, epochs as in SINGLE_LAYER: (task, jitter) -> learning rate
JITTER_CHECK = {
    ('circles', 0.0): 0.01, ('circles', 0.03): 0.01, ('moons', 0.0): 0.001, ('moons', 0.03): 0.001,
    ('xor', 0.0): 0.01, ('xor', 0.03): 0.01, ('spiral', 0.0): 0.01, ('spiral', 0.03): 0.01,
    ('vowel', 0.0): 0.003, ('vowel', 0.03): 0.003, ('mnist', 0.0): 0.0003, ('mnist', 0.03): 0.0003,
    ('fashion', 0.0): 0.0003, ('fashion', 0.03): 0.0003, ('cifar10', 0.0): 0.0003, ('cifar10', 0.03): 0.0003,
    ('blood', 0.0): 0.0003, ('blood', 0.03): 0.0003,
}
