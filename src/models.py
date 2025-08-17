"""
Data models for the manga translation pipeline.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import pandas as pd


@dataclass
class TextRegion:
    """Represents a detected text region from OCR."""
    text: str
    confidence: float
    polygon: List[Tuple[float, float]]  # [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    
    @property
    def bounding_box(self) -> Tuple[float, float, float, float]:
        """Get bounding box coordinates (x_min, y_min, x_max, y_max)."""
        x_coords = [point[0] for point in self.polygon]
        y_coords = [point[1] for point in self.polygon]
        return min(x_coords), min(y_coords), max(x_coords), max(y_coords)


@dataclass
class TextCluster:
    """Represents a cluster of related text regions."""
    cluster_id: int
    text_regions: List[TextRegion]
    
    @property
    def combined_text(self) -> str:
        """Get combined text from all regions in the cluster."""
        return " ".join(region.text for region in self.text_regions)
    
    @property
    def bounding_box(self) -> Tuple[float, float, float, float]:
        """Get combined bounding box for the entire cluster."""
        if not self.text_regions:
            return 0, 0, 0, 0
        
        all_x_coords = []
        all_y_coords = []
        
        for region in self.text_regions:
            for point in region.polygon:
                all_x_coords.append(point[0])
                all_y_coords.append(point[1])
        
        return min(all_x_coords), min(all_y_coords), max(all_x_coords), max(all_y_coords)
    
    @property
    def average_confidence(self) -> float:
        """Get average confidence score for the cluster."""
        if not self.text_regions:
            return 0.0
        return sum(region.confidence for region in self.text_regions) / len(self.text_regions)


@dataclass
class TranslationResult:
    """Represents a translation result."""
    original_text: str
    translated_text: str
    confidence: float
    processing_time: float
    model_used: str


@dataclass
class ProcessingResult:
    """Represents the result of processing a manga page."""
    image_path: Path
    text_clusters: List[TextCluster]
    translations: Dict[int, TranslationResult]  # cluster_id -> translation
    processing_time: float
    success: bool
    error_message: Optional[str] = None


@dataclass
class ChapterResult:
    """Represents the result of processing an entire chapter."""
    chapter_name: str
    chapter_path: Path
    pages: List[ProcessingResult]
    cbz_path: Optional[Path] = None
    total_processing_time: float = 0.0
    
    @property
    def success_rate(self) -> float:
        """Get success rate for the chapter."""
        if not self.pages:
            return 0.0
        successful_pages = sum(1 for page in self.pages if page.success)
        return successful_pages / len(self.pages)


class OCRResultsDataFrame:
    """Wrapper for OCR results in DataFrame format with type safety."""
    
    def __init__(self, df: pd.DataFrame):
        self._validate_dataframe(df)
        self.df = df
    
    def _validate_dataframe(self, df: pd.DataFrame) -> None:
        """Validate that DataFrame has required columns."""
        required_columns = ['text', 'score', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4']
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            raise ValueError(f"DataFrame missing required columns: {missing_columns}")
    
    def filter_by_confidence(self, min_confidence: float) -> "OCRResultsDataFrame":
        """Filter results by minimum confidence score."""
        filtered_df = self.df[self.df['score'] >= min_confidence].reset_index(drop=True)
        return OCRResultsDataFrame(filtered_df)
    
    def to_text_regions(self) -> List[TextRegion]:
        """Convert DataFrame to list of TextRegion objects."""
        regions = []
        for _, row in self.df.iterrows():
            polygon = [
                (row['x1'], row['y1']),
                (row['x2'], row['y2']),
                (row['x3'], row['y3']),
                (row['x4'], row['y4'])
            ]
            regions.append(TextRegion(
                text=str(row['text']),
                confidence=float(row['score']),
                polygon=polygon
            ))
        return regions
    
    def add_cluster_column(self, clusters: List[List[int]]) -> "OCRResultsDataFrame":
        """Add cluster information to the DataFrame."""
        df_copy = self.df.copy()
        cluster_col = [-1] * len(df_copy)
        
        for cluster_idx, cluster in enumerate(clusters):
            for row_idx in cluster:
                if row_idx < len(cluster_col):
                    cluster_col[row_idx] = cluster_idx
        
        df_copy['cluster'] = cluster_col
        return OCRResultsDataFrame(df_copy)
    
    def get_clusters(self) -> List[TextCluster]:
        """Convert DataFrame with cluster column to list of TextCluster objects."""
        if 'cluster' not in self.df.columns:
            raise ValueError("DataFrame must have 'cluster' column")
        
        clusters = []
        for cluster_id in self.df['cluster'].unique():
            if cluster_id == -1:  # Skip unclustered items
                continue
            
            cluster_df = self.df[self.df['cluster'] == cluster_id]
            text_regions = []
            
            for _, row in cluster_df.iterrows():
                polygon = [
                    (row['x1'], row['y1']),
                    (row['x2'], row['y2']),
                    (row['x3'], row['y3']),
                    (row['x4'], row['y4'])
                ]
                text_regions.append(TextRegion(
                    text=str(row['text']),
                    confidence=float(row['score']),
                    polygon=polygon
                ))
            
            clusters.append(TextCluster(cluster_id, text_regions))
        
        return clusters
    
    @property
    def empty(self) -> bool:
        """Check if DataFrame is empty."""
        return self.df.empty
    
    def __len__(self) -> int:
        """Get number of rows in DataFrame."""
        return len(self.df)