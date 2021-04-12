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
        "Programming Language :: Python :: 3",
        "License :: OSI Approved",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.6',
)