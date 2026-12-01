from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


class MaskOutput:
    """Write official-ID masks to a directory or an atomically completed ZIP."""

    def __init__(self,path,expected_names):
        self.path=Path(path)
        self.expected=set(expected_names)
        if not self.expected or len(self.expected)!=len(expected_names):
            raise ValueError('Expected unique image names')
        self.written=set()
        self.archive=None
        self.partial=self.path.with_name(self.path.name+'.part')

    def __enter__(self):
        if self.path.exists():raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.suffix.lower()=='.zip':
            self.archive=zipfile.ZipFile(self.partial,'x',compression=zipfile.ZIP_DEFLATED)
        else:self.path.mkdir()
        return self

    def write(self,name,mask):
        if Path(name).name!=name or name not in self.expected or name in self.written:
            raise ValueError('Unexpected or duplicate mask name')
        if mask.dtype!=np.uint8 or mask.shape!=(1024,1024) or mask.min()<1 or mask.max()>8:
            raise ValueError('Masks must be 1024x1024 uint8 with official IDs 1..8')
        image=Image.fromarray(mask)
        if self.archive is not None:
            buffer=BytesIO();image.save(buffer,format='PNG')
            self.archive.writestr(name,buffer.getvalue())
        else:image.save(self.path/name)
        self.written.add(name)

    def __exit__(self,exc_type,exc_value,traceback):
        if self.archive is not None:self.archive.close()
        if exc_type is not None:return False
        if self.written!=self.expected:raise RuntimeError('Incomplete prediction output')
        if self.archive is not None:
            with zipfile.ZipFile(self.partial) as archive:
                if set(archive.namelist())!=self.expected or archive.testzip() is not None:
                    raise RuntimeError('ZIP integrity verification failed')
            if self.path.exists():raise FileExistsError(self.path)
            os.replace(self.partial,self.path)
        return False
