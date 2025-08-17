"""
Tests for data models.
"""

import pytest
import pandas as pd

from src.models import TextRegion, TextCluster, TranslationResult, OCRResultsDataFrame


class TestTextRegion:
    """Test TextRegion model."""
    
    def test_creation(self):
        """Test TextRegion creation."""
        polygon = [(0, 0), (100, 0), (100, 50), (0, 50)]
        region = TextRegion(
            text="Hello World",
            confidence=0.95,
            polygon=polygon
        )
        
        assert region.text == "Hello World"
        assert region.confidence == 0.95
        assert region.polygon == polygon
    
    def test_bounding_box(self):
        """Test bounding box calculation."""
        polygon = [(10, 20), (110, 25), (105, 75), (5, 70)]
        region = TextRegion(
            text="Test",
            confidence=0.9,
            polygon=polygon
        )
        
        x_min, y_min, x_max, y_max = region.bounding_box
        assert x_min == 5
        assert y_min == 20
        assert x_max == 110
        assert y_max == 75


class TestTextCluster:
    """Test TextCluster model."""
    
    def test_creation(self):
        """Test TextCluster creation."""
        region1 = TextRegion("Hello", 0.9, [(0, 0), (50, 0), (50, 25), (0, 25)])
        region2 = TextRegion("World", 0.8, [(60, 0), (110, 0), (110, 25), (60, 25)])
        
        cluster = TextCluster(cluster_id=1, text_regions=[region1, region2])
        
        assert cluster.cluster_id == 1
        assert len(cluster.text_regions) == 2
        assert cluster.text_regions[0] == region1
        assert cluster.text_regions[1] == region2
    
    def test_combined_text(self):
        """Test combined text from multiple regions."""
        region1 = TextRegion("Hello", 0.9, [(0, 0), (50, 0), (50, 25), (0, 25)])
        region2 = TextRegion("World", 0.8, [(60, 0), (110, 0), (110, 25), (60, 25)])
        
        cluster = TextCluster(cluster_id=1, text_regions=[region1, region2])
        
        assert cluster.combined_text == "Hello World"
    
    def test_combined_text_empty(self):
        """Test combined text with no regions."""
        cluster = TextCluster(cluster_id=1, text_regions=[])
        assert cluster.combined_text == ""
    
    def test_bounding_box(self):
        """Test cluster bounding box calculation."""
        region1 = TextRegion("Hello", 0.9, [(10, 20), (60, 20), (60, 45), (10, 45)])
        region2 = TextRegion("World", 0.8, [(70, 25), (120, 25), (120, 50), (70, 50)])
        
        cluster = TextCluster(cluster_id=1, text_regions=[region1, region2])
        
        x_min, y_min, x_max, y_max = cluster.bounding_box
        assert x_min == 10
        assert y_min == 20
        assert x_max == 120
        assert y_max == 50
    
    def test_bounding_box_empty(self):
        """Test bounding box with no regions."""
        cluster = TextCluster(cluster_id=1, text_regions=[])
        assert cluster.bounding_box == (0, 0, 0, 0)
    
    def test_average_confidence(self):
        """Test average confidence calculation."""
        region1 = TextRegion("Hello", 0.9, [(0, 0), (50, 0), (50, 25), (0, 25)])
        region2 = TextRegion("World", 0.7, [(60, 0), (110, 0), (110, 25), (60, 25)])
        
        cluster = TextCluster(cluster_id=1, text_regions=[region1, region2])
        
        assert cluster.average_confidence == 0.8  # (0.9 + 0.7) / 2
    
    def test_average_confidence_empty(self):
        """Test average confidence with no regions."""
        cluster = TextCluster(cluster_id=1, text_regions=[])
        assert cluster.average_confidence == 0.0


class TestTranslationResult:
    """Test TranslationResult model."""
    
    def test_creation(self):
        """Test TranslationResult creation."""
        result = TranslationResult(
            original_text="Hello",
            translated_text="Bonjour",
            confidence=0.95,
            processing_time=1.5,
            model_used="gemma3:12b"
        )
        
        assert result.original_text == "Hello"
        assert result.translated_text == "Bonjour"
        assert result.confidence == 0.95
        assert result.processing_time == 1.5
        assert result.model_used == "gemma3:12b"


class TestOCRResultsDataFrame:
    """Test OCRResultsDataFrame wrapper."""
    
    def create_sample_dataframe(self):
        """Create a sample OCR DataFrame for testing."""
        data = {
            'text': ['Hello', 'World', 'Test'],
            'score': [0.9, 0.8, 0.6],
            'x1': [0, 60, 120], 'y1': [0, 0, 0],
            'x2': [50, 110, 170], 'y2': [0, 0, 0],
            'x3': [50, 110, 170], 'y3': [25, 25, 25],
            'x4': [0, 60, 120], 'y4': [25, 25, 25]
        }
        return pd.DataFrame(data)
    
    def test_creation_valid(self):
        """Test creation with valid DataFrame."""
        df = self.create_sample_dataframe()
        ocr_df = OCRResultsDataFrame(df)
        
        assert len(ocr_df) == 3
        assert not ocr_df.empty
    
    def test_creation_invalid_missing_columns(self):
        """Test creation with invalid DataFrame (missing columns)."""
        df = pd.DataFrame({'text': ['Hello'], 'score': [0.9]})  # Missing coordinate columns
        
        with pytest.raises(ValueError, match="DataFrame missing required columns"):
            OCRResultsDataFrame(df)
    
    def test_filter_by_confidence(self):
        """Test confidence filtering."""
        df = self.create_sample_dataframe()
        ocr_df = OCRResultsDataFrame(df)
        
        filtered = ocr_df.filter_by_confidence(0.75)
        
        assert len(filtered) == 2  # Only 'Hello' (0.9) and 'World' (0.8)
        assert 'Test' not in filtered.df['text'].values  # 0.6 < 0.75
    
    def test_to_text_regions(self):
        """Test conversion to TextRegion objects."""
        df = self.create_sample_dataframe()
        ocr_df = OCRResultsDataFrame(df)
        
        regions = ocr_df.to_text_regions()
        
        assert len(regions) == 3
        assert isinstance(regions[0], TextRegion)
        assert regions[0].text == 'Hello'
        assert regions[0].confidence == 0.9
        assert regions[0].polygon == [(0, 0), (50, 0), (50, 25), (0, 25)]
    
    def test_add_cluster_column(self):
        """Test adding cluster information."""
        df = self.create_sample_dataframe()
        ocr_df = OCRResultsDataFrame(df)
        
        clusters = [[0, 1], [2]]  # First two items in cluster 0, third item in cluster 1
        clustered = ocr_df.add_cluster_column(clusters)
        
        assert 'cluster' in clustered.df.columns
        assert clustered.df['cluster'].tolist() == [0, 0, 1]
    
    def test_get_clusters(self):
        """Test conversion to TextCluster objects."""
        df = self.create_sample_dataframe()
        ocr_df = OCRResultsDataFrame(df)
        
        # Add cluster column
        clusters_indices = [[0, 1], [2]]
        clustered = ocr_df.add_cluster_column(clusters_indices)
        
        clusters = clustered.get_clusters()
        
        assert len(clusters) == 2
        assert isinstance(clusters[0], TextCluster)
        assert clusters[0].cluster_id == 0
        assert len(clusters[0].text_regions) == 2
        assert clusters[0].combined_text == "Hello World"
        
        assert clusters[1].cluster_id == 1
        assert len(clusters[1].text_regions) == 1
        assert clusters[1].combined_text == "Test"
    
    def test_get_clusters_no_cluster_column(self):
        """Test get_clusters without cluster column."""
        df = self.create_sample_dataframe()
        ocr_df = OCRResultsDataFrame(df)
        
        with pytest.raises(ValueError, match="DataFrame must have 'cluster' column"):
            ocr_df.get_clusters()
    
    def test_empty_dataframe(self):
        """Test with empty DataFrame."""
        columns = ['text', 'score', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4']
        df = pd.DataFrame(columns=columns)
        ocr_df = OCRResultsDataFrame(df)
        
        assert ocr_df.empty
        assert len(ocr_df) == 0
        assert ocr_df.to_text_regions() == []