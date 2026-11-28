"""Load the packet producer under a distinct name from the archived Inspector experiment."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

spec = spec_from_file_location('echo_packet_producer',Path(__file__).with_name('experiment.py'))
producer = module_from_spec(spec)
spec.loader.exec_module(producer)
