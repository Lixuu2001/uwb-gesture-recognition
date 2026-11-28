"""Check a two-link rigid-versus-flexed control using the pinned index finger geometry."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

EXPECTED = 'ac14d09dd12b62c3ca62233d0ac646101cc718146dda76e26d0b993a91abf399'


def fixture(source):
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    root = ET.fromstring(raw)
    mid = root.find(".//body[@name='rh_ffmiddle']")
    distal = mid.find("body[@name='rh_ffdistal']")
    a, b = [tuple(map(float, obj.attrib['pos'].split())) for obj in (mid, distal)]
    assert a[:2] == b[:2] == (0.,0.) and a[2] > 0 and b[2] > 0
    units = root.find('compiler').attrib['angle']
    joint = root.find(".//default[@class='middle_distal']/joint")
    lo, hi = map(float,joint.attrib['range'].split())
    assert units == 'radian' and lo <= 0 and hi >= math.pi/4
    records=[]
    for angle in (0.,math.pi/4):
        # Three landmark origins in the finger's local sagittal plane.
        y = [0.,0.,-b[2]*math.sin(angle)]
        z = [0.,a[2],a[2]+b[2]*math.cos(angle)]
        cy,cz=sum(y)/3,sum(z)/3
        centered = [(i-cy,j-cz) for i,j in zip(y,z)]
        assert abs(sum(i for i,j in centered))+abs(sum(j for i,j in centered))<1.e-14
        assert abs(math.dist((y[1],z[1]),(y[2],z[2]))-b[2])<1.e-12
        records.append(dict(flexion_deg=math.degrees(angle),centroid_aligned_span_m=max(z)-min(z)))
    return dict(xml_sha256=EXPECTED,index_links_m=[a[2],b[2]],poses=records,
                difference_m=records[1]['centroid_aligned_span_m']-records[0]['centroid_aligned_span_m'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('xml',type=Path)
    print(json.dumps(fixture(parser.parse_args().xml),indent=2))
