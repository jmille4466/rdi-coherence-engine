from setuptools import setup, find_packages

setup(
    name="rdi-coherence-engine",
    version="0.1.0",
    author="Joe R. Miller",
    author_email="joemiller137@gmail.com",
    description="Non-Markovian memory system with bounded variance control",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "matplotlib>=3.5.0",
    ],
)