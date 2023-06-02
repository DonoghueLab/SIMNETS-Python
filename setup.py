import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="simnets-python-ntolley",
    version="0.0.dev0",
    author="Nicholas Tolley",
    author_email="nicholas_tolley@brown.edu",
    description="SIMNETS analysis toolbox.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ntolley/simnets-python",
    packages=setuptools.find_packages(),
    classifiers=[
        'Intended Audience :: Science/Research',
        'Intended Audience :: Developers',
        'License :: OSI Approved',
        'Programming Language :: Python',
        'Topic :: Software Development',
        'Topic :: Scientific/Engineering',
        'Operating System :: Microsoft :: Windows',
        'Operating System :: POSIX',
        'Operating System :: Unix',
        'Operating System :: MacOS',
    ],
    install_requires=[
        'numpy',
        'numba',
        'scikit-learn',
        'scipy',
        'elephant',
        'matplotlib',
        'quantities'
    ],
    python_requires='>=3.6',
)
