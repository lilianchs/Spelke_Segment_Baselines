"""Setup script"""

from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent

setup(
    name="segbench",
    version="1.0.0",
    author_email="lilianch@stanford.edu",
    description="Unified segmentation baselines for point-based and automatic segmentation",
    url="https://github.com/your-username/segmentation-baselines",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "Pillow>=9.0.0",
        "opencv-python>=4.5.0",
        "scipy>=1.7.0",
        "scikit-image>=0.19.0",
        "matplotlib>=3.5.0",
        "h5py>=3.7.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "pycocotools>=2.0.6",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=3.0",
            "black>=22.0",
            "flake8>=4.0",
            "mypy>=0.950",
        ],
    },
    entry_points={
        "console_scripts": [
            "segbench-pointseg=scripts.run_pointseg:main",
            "segbench-autoseg=scripts.run_autoseg:main",
            "segbench-all=scripts.run_all_baselines:main",
        ],
    },
)