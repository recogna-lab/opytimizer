import re

from setuptools import find_packages, setup

REPOSITORY = "https://github.com/recogna-lab/opytimizer"

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

# PyPI does not resolve paths relative to the repository
long_description = re.sub(
    r'(src|srcset)="(?!https?:)', rf'\1="{REPOSITORY}/raw/main/', long_description
)
long_description = re.sub(
    r"\]\((?!https?:|#)", f"]({REPOSITORY}/blob/main/", long_description
)

setup(
    name="opytimizer",
    version="6.0.0",
    description="Nature-Inspired Python Optimizer",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Recogna",
    author_email="d.rodrigues@unesp.br",
    url="https://github.com/recogna-lab/opytimizer",
    license="Apache 2.0",
    python_requires=">=3.10",
    install_requires=[
        "coverage>=5.5",
        "dill>=0.3.4",
        "graphviz>=0.20.1",
        "matplotlib>=3.3.4",
        "networkx>=2.5.1",
        "numpy>=1.19.5",
        "opytimark>=1.0.7",
        "plotly>=5.13.0",
        "pre-commit>=2.17.0",
        "pylint>=2.7.2",
        "pytest>=6.2.2",
        "scipy>=1.14.0",
        "tqdm>=4.49.0",
        "typing_extensions>=4.15.0",
    ],
    extras_require={
        "tests": [
            "coverage",
            "pytest",
            "pytest-pep8",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Topic :: Software Development :: Libraries",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    packages=find_packages(),
    # Tables of the CEC suites and approximated Pareto fronts of the RE suite
    package_data={
        "opytimizer.benchmarks": [
            "data/cec2011/*.txt",
            "data/cec2022/*.txt",
            "data/re/*",
        ]
    },
    include_package_data=True,
)
