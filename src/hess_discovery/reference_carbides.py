"""Original carbide assignments and mixed-carbide lookup; tuple ordering is preserved."""
REFERENCES = ("CrC", "HfC", "MoC", "NbC", "Re2C", "ScC", "TaC", "TiC", "VC", "WC", "YC2", "ZrC")
binary_carbide_formation_energy = {
    ('Sc','Ti'):None, ('Sc','V'):0.179, ('Sc','Cr'):None, ('Sc','Y'):0.096,
    ('Sc','Zr'):-0.015, ('Sc','Nb'):0.1, ('Sc','Mo'):None, ('Sc','Hf'):-0.002,
    ('Sc','Ta'):None, ('Sc','W'):None, ('Sc','Re'):-0.261, ('Ti','V'):0.093,
    ('Ti','Cr'):0.084, ('Ti','Y'):0.364, ('Ti','Zr'):0.038, ('Ti','Nb'):0.054,
    ('Ti','Mo'):-0.134, ('Ti','Hf'):0.029, ('Ti','Ta'):0.084, ('Ti','W'):0.023,
    ('Ti','Re'):-0.352, ('V','Cr'):0.045, ('V','Nb'):0.091, ('V','Mo'):-0.059,
    ('V','Hf'):0.034, ('V','Ta'):-0.111, ('V','W'):-0.061, ('V','Re'):-0.309,
    ('Cr','Y'):None, ('Cr','Zr'):0.004, ('Cr','Nb'):0.037, ('Cr','Mo'):0.106,
    ('Cr','Hf'):0.085, ('Cr','Ta'):0.060, ('Cr','W'):0.121, ('Cr','Re'):0.133,
    ('Y','Zr'):0.113, ('Y','Nb'):None, ('Y','Mo'):None, ('Y','Hf'):None,
    ('Y','Ta'):None, ('Y','W'):None, ('Y','Re'):-0.255, ('Zr','Nb'):0.111,
    ('Zr','Mo'):-0.139, ('Zr','Hf'):0.002, ('Zr','Ta'):0.153, ('Zr','W'):-0.140,
    ('Zr','Re'):-0.347, ('Nb','Mo'):-0.069, ('Nb','Hf'):0.114, ('Nb','Ta'):0.011,
    ('Nb','W'):0.027, ('Nb','Re'):-0.017, ('Mo','Hf'):-0.173, ('Mo','Ta'):-0.104,
    ('Mo','W'):-0.0, ('Mo','Re'):-0.029, ('Hf','Ta'):0.148, ('Hf','W'):-0.169,
    ('Hf','Re'):-0.409, ('Ta','W'):-0.028, ('Ta','Re'):-0.247, ('W','Re'):0.043
}
