"""
Question answering dataset loaders (LC-QUAD, LC-QuAD 2.0, etc.).
"""

from .base_qa import BaseQADataLoader
from .lcquad_loader import LCQuadDataLoader, create_lcquad_loader
from .lcquad2_loader import LCQuAD2DataLoader, create_lcquad2_loader

__all__ = ['BaseQADataLoader', 'LCQuadDataLoader', 'create_lcquad_loader', 
           'LCQuAD2DataLoader', 'create_lcquad2_loader']

