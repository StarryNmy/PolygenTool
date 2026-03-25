from setuptools import setup, find_packages

setup(
    name='polygen',
    version='0.1',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'dm-sonnet<=1.34',
        'tensorflow==1.14',
        'tensor2tensor==1.15',
        'networkx',
        'matplotlib',
        'six',
    ],
)
