"""Partition the licensed W17 surface for illustrative selection/explosion.

Triangles, vertex attributes, textures and assembled shape are preserved exactly.
Bodywork region boundaries are display cuts, not validated manufacturing joints.
Run from the repository root after downloading the original GLB into tmp/twin-reference.
"""
import copy
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

SOURCE = Path('tmp/twin-reference/mercedes-w17-source.glb')
OUTPUT = Path('src/dashboard/public/models/mercedes-w17.glb')


def prepare():
    source = SOURCE.read_bytes()
    json_length = struct.unpack_from('<I', source, 12)[0]
    doc = json.loads(source[20:20 + json_length])
    binary_offset = 20 + json_length
    binary_length = struct.unpack_from('<I', source, binary_offset)[0]
    binary = bytearray(source[binary_offset + 8:binary_offset + 8 + binary_length])

    def accessor(index):
        a = doc['accessors'][index]
        view = doc['bufferViews'][a['bufferView']]
        dtype = {5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']]
        size = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        offset = view.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = view.get('byteStride', np.dtype(dtype).itemsize * size)
        return np.ndarray((a['count'], size), dtype=dtype, buffer=binary,
                          offset=offset, strides=(stride, np.dtype(dtype).itemsize)).copy()

    groups = {key: [] for key in ['front-wing', 'fl', 'fr', 'cockpit', 'floor', 'power-unit', 'rl', 'rr', 'rear-wing']}
    counts = dict.fromkeys(groups, 0)
    original_count = 0
    meshes = []
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            assert primitive.get('mode', 4) == 4
            positions = accessor(primitive['attributes']['POSITION'])
            indices = accessor(primitive['indices']).reshape(-1, 3)
            centers = positions[indices].mean(axis=1)
            material = doc['materials'][primitive['material']]['name']
            original_count += len(indices)
            labels = []
            for x, longitudinal, down in centers:
                height = -down
                if material in ['sidewall.007', 'tread_medium.007', 'mercedes_wheel_hub.007', 'discs.007']:
                    label = ('f' if longitudinal > 0 else 'r') + ('l' if x > 0 else 'r')
                elif longitudinal > 2.15:
                    label = 'front-wing'
                elif longitudinal < -2.18 and height > .5:
                    label = 'rear-wing'
                elif longitudinal < -.35 and abs(x) < .31 and height > .58:
                    label = 'power-unit'
                elif height < .24 or (abs(x) > .34 and -1.8 < longitudinal < .8):
                    label = 'floor'
                else:
                    label = 'cockpit'
                labels.append(label)
            labels = np.array(labels)
            for part in groups:
                subset = indices[labels == part].astype('<u4').reshape(-1)
                if not len(subset):
                    continue
                while len(binary) % 4:
                    binary.append(0)
                view_index = len(doc['bufferViews'])
                doc['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=subset.nbytes, target=34963))
                binary.extend(subset.tobytes())
                accessor_index = len(doc['accessors'])
                doc['accessors'].append(dict(bufferView=view_index, componentType=5125, count=len(subset), type='SCALAR'))
                p = copy.deepcopy(primitive)
                p['indices'] = accessor_index
                mesh_index = len(meshes)
                meshes.append(dict(name=f'{part}_{material}', primitives=[p]))
                groups[part].append(mesh_index)
                counts[part] += len(subset) // 3
    assert sum(counts.values()) == original_count and all(counts.values())
    # The source's composed transforms are x -> x, y -> z, z -> -y.
    nodes = [dict(name='SF26_Display_Assemblies', children=[],
                  matrix=[1,0,0,0, 0,0,1,0, 0,-1,0,0, 0,0,0,1])]
    for part, children in groups.items():
        group_index = len(nodes)
        nodes[0]['children'].append(group_index)
        nodes.append(dict(name=part, children=[]))
        for mesh_index in children:
            nodes[group_index]['children'].append(len(nodes))
            nodes.append(dict(name=meshes[mesh_index]['name'], mesh=mesh_index))
    doc.update(nodes=nodes, meshes=meshes, scenes=[dict(nodes=[0])], scene=0)
    doc['buffers'] = [dict(byteLength=len(binary))]
    doc['asset']['copyright'] = '2026 Mercedes W17 by Dave Love SketchFab, CC BY 4.0. Illustrative display partition by PITWALL.'
    json_bytes = json.dumps(doc, separators=(',', ':')).encode()
    json_bytes += b' ' * (-len(json_bytes) % 4)
    binary += b'\x00' * (-len(binary) % 4)
    result = struct.pack('<III', 0x46546C67, 2, 28+len(json_bytes)+len(binary))
    result += struct.pack('<II', len(json_bytes), 0x4E4F534A) + json_bytes
    result += struct.pack('<II', len(binary), 0x004E4942) + binary
    OUTPUT.write_bytes(result)
    audit = dict(sourceSha256=hashlib.sha256(source).hexdigest(), outputSha256=hashlib.sha256(result).hexdigest(),
                 originalTriangles=original_count, outputTriangles=sum(counts.values()), trianglesByGroup=counts,
                 note='Original surface preserved. Bodywork region boundaries are illustrative display cuts.')
    OUTPUT.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    prepare()
