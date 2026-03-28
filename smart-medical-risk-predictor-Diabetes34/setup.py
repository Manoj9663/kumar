from setuptools import setup, find_packages

setup(
    name="ml_project",
    version="1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib"
    ],
)