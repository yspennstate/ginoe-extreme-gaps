Programs for Figure 1. They need numpy, scipy and matplotlib. Run from this folder:

    python mc_ginoe.py --wave 1        samples, N = 64 to 1024
    python mc_ginoe.py --wave 2        samples, N = 2048 and 4096
    python analyze_mc.py --N 64        smallest and largest gap of each sample; repeat for each N
    python make_figures.py             writes ../collapses.pdf

The samples are written to the folder data. The seed of each wave is fixed in mc_ginoe.py.
pfaffian_bulk.py holds the bulk kernel and two-point function; collapse_tests.py prints the
comparison of the samples with the limit laws (option --C is the constant exp(c_b)).
