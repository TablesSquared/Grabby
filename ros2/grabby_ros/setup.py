from setuptools import setup

name = "grabby_ros"
setup(
    name=name,
    version="0.1.0",
    packages=[name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml"]),
        (f"share/{name}/launch", ["launch/grabby.launch.py"]),
    ],
    entry_points={"console_scripts": [f"node = {name}.node:main"]},
)
