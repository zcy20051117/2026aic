"""Mechanically flatten the inference dependency graph into readable Python.

This is a build-time tool only. The delivered script does not decompress,
extract, dynamically execute, or import any of the source project modules.
"""
import ast
import copy
import importlib.util
import json
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
modules = {}
with tarfile.open(ROOT / 'memorization_code_and_config.tar.gz') as archive:
    for item in archive.getmembers():
        path = item.name.removeprefix('./')
        if path.startswith('vendor/dinov3-main/'):
            path = path.removeprefix('vendor/dinov3-main/')
        if path.endswith('.py') and path.startswith(('dinov3/', 'aic_dual_m2f/')):
            source = archive.extractfile(item).read().decode('utf-8')
            package = path.endswith('/__init__.py')
            name = path[:-12] if package else path[:-3]
            modules[name.replace('/', '.')] = (ast.parse(source), package)


def absolute(module, node):
    package = module if modules[module][1] else module.rpartition('.')[0]
    return importlib.util.resolve_name('.' * node.level + (node.module or ''), package)


def assigned(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
        return [node.name]
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)]
    if isinstance(node, ast.Try):
        result = []
        for child in node.body + [n for h in node.handlers for n in h.body]:
            result.extend(assigned(child))
        return result
    return []


definitions, imports = {}, {}
for module, (tree, _) in modules.items():
    definitions[module] = {name: node for node in tree.body for name in assigned(node)}
    imports[module] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                imports[module][alias.asname or alias.name.split('.')[0]] = (node, alias)

selected, ordered, mapping = set(), [], defaultdict(dict)
external = {}


def request(module, name):
    if (module, name) in mapping:
        return mapping[module, name]
    if name in definitions[module]:
        mapping[module, name] = (module, name)
        node = definitions[module][name]
        key = (module, id(node))
        if key not in selected:
            selected.add(key)
            for bound in assigned(node):
                mapping[module, bound] = (module, bound)
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                    if child.id in definitions[module] or child.id in imports[module]:
                        request(module, child.id)
            ordered.append((module, node))
        return (module, name)
    if name in imports[module]:
        node, alias = imports[module][name]
        target = absolute(module, node) if isinstance(node, ast.ImportFrom) else alias.name
        if target.startswith(('dinov3', 'aic_dual_m2f')):
            if not isinstance(node, ast.ImportFrom):
                raise ValueError(f'Unsupported module alias: {module}: {ast.unparse(node)}')
            result = request(target, alias.name)
        else:
            if isinstance(node, ast.ImportFrom):
                single = ast.ImportFrom(module=node.module, names=[copy.deepcopy(alias)], level=0)
            else:
                single = ast.Import(names=[copy.deepcopy(alias)])
            external[ast.unparse(single)] = single
            result = ('external', name)
        mapping[module, name] = result
        return result
    raise KeyError((module, name))


roots = {
    'dinov3.hub.backbones': ['dinov3_vitl16'],
    'aic_dual_m2f.models.adapter': ['TrainableDINOv3Adapter'],
    'aic_dual_m2f.models.mask2former': ['TrainableMask2FormerHead'],
    'aic_dual_m2f.models.model': ['SingleEncoderMask2Former'],
    'aic_dual_m2f.models.postprocess': ['semantic_scores'],
}
for module, symbols in roots.items():
    for name in symbols:
        request(module, name)

# Resolve collisions such as Mlp implementations without changing state_dict keys.
owners = defaultdict(set)
for module, node in ordered:
    for name in assigned(node):
        owners[name].add(module)
renames = {}
for name, mods in owners.items():
    for module in mods:
        renames[module, name] = name if len(mods) == 1 else module.split('.')[-1] + '_' + name


class Flatten(ast.NodeTransformer):
    def __init__(self, module):
        self.module = module

    def visit_Name(self, node):
        resolved = mapping.get((self.module, node.id))
        if resolved in renames:
            node.id = renames[resolved]
        return node

    def visit_ImportFrom(self, node):
        if node.module == '__future__':
            return None
        if absolute(self.module, node).startswith(('dinov3', 'aic_dual_m2f')):
            return None
        return node


parts = [
    '#!/usr/bin/env python3\n',
    '"""AIC DINO-only semantic segmentation: readable, self-contained source.\n\n'
    '依赖：Python 3.10+、PyTorch 2.7+、NumPy、Pillow。\n'
    '使用完整 best.pth，无需 YOLO 权重、原始 DINO 权重或原项目目录。\n'
    '输入为 1024 x 1024 RGB 图片，输出为原项目的 1..8 类别编号 PNG。\n'
    '目录：命令行与模型加载在文件末尾；前部依次为 DINO、Adapter、Decoder。\n\n'
    'DINOv3-derived source: Copyright (c) Meta Platforms, Inc. and affiliates.\n'
    'Use and distribution are governed by the DINOv3 License Agreement.\n'
    'Original upstream copyright notices are retained here.\n"""\n',
    'from __future__ import annotations\n',
    '\n# Standard-library and third-party imports\n',
    '\n'.join(sorted(external)),
    '\nimport argparse\nimport gc\nimport json\nimport time\nfrom pathlib import Path\nfrom PIL import Image\n',
]
for module, node in ordered:
    new = Flatten(module).visit(copy.deepcopy(node))
    if isinstance(new, (ast.ClassDef, ast.FunctionDef)):
        new.name = renames[module, node.name]
    parts.extend(['\n\n# ' + '=' * 76 + '\n# Source: ' + module + '\n# ' + '=' * 76 + '\n', ast.unparse(ast.fix_missing_locations(new))])
parts.append('\n\n' + (ROOT / 'readable_inference_entry.py').read_text(encoding='utf-8'))
with tarfile.open(ROOT / 'memorization_code_and_config.tar.gz') as archive:
    licenses = [m for m in archive.getmembers() if m.name.endswith('/LICENSE') and 'dinov3-main' in m.name]
    for member in licenses:
        license_text = archive.extractfile(member).read().decode('utf-8')
        parts.append('\n\n# DINOv3 license\n' + '\n'.join('# ' + line for line in license_text.splitlines()))
output = '\n'.join(parts) + '\n'
compile(output, 'inference_single_file.py', 'exec')
(ROOT / 'inference_single_file.py').write_text(output, encoding='utf-8', newline='\n')
print(json.dumps({'lines': len(output.splitlines()), 'bytes': len(output.encode()), 'definitions': len(ordered), 'modules': len({m for m, n in ordered})}))
