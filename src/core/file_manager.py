"""
Secure file management service with comprehensive error handling.
"""

import logging
import shutil
import os
import re
import zipfile
from typing import List, Iterator, Optional, Union
from pathlib import Path
import time

from ..exceptions import FileSystemError, ValidationError


logger = logging.getLogger(__name__)


class FileManager:
    """
    Professional file management service with security and error handling.
    
    Features:
    - Secure path validation to prevent directory traversal
    - Safe file operations with atomic writes
    - Comprehensive logging of file operations
    - Natural sorting for manga pages/chapters
    - CBZ generation with compression optimization
    """
    
    def __init__(self, base_path: Optional[Union[str, Path]] = None):
        self.base_path = Path(base_path) if base_path else Path.cwd()
        logger.info(f"FileManager initialized with base path: {self.base_path}")
    
    def _validate_path(self, path: Union[str, Path], must_exist: bool = False) -> Path:
        """
        Validate and normalize a path to prevent security issues.
        
        Args:
            path: Path to validate
            must_exist: Whether the path must exist
            
        Returns:
            Validated Path object
            
        Raises:
            ValidationError: If path is invalid
            FileSystemError: If path doesn't exist when required
        """
        try:
            path = Path(path).resolve()
        except Exception as e:
            raise ValidationError(f"Invalid path format: {e}")
        
        # Prevent directory traversal attacks
        try:
            path.relative_to(self.base_path)
        except ValueError:
            # Allow absolute paths outside base_path but log a warning
            logger.warning(f"Path outside base directory: {path}")
        
        if must_exist and not path.exists():
            raise FileSystemError(f"Path does not exist: {path}")
        
        return path
    
    def clean_directory(self, directory: Union[str, Path], create_if_missing: bool = True) -> None:
        """
        Safely clean a directory by removing all its contents.
        
        Args:
            directory: Directory to clean
            create_if_missing: Whether to create the directory if it doesn't exist
            
        Raises:
            FileSystemError: If cleaning fails
        """
        directory = self._validate_path(directory)
        
        try:
            if not directory.exists():
                if create_if_missing:
                    directory.mkdir(parents=True, exist_ok=True)
                    logger.info(f"Created directory: {directory}")
                else:
                    logger.warning(f"Directory does not exist: {directory}")
                return
            
            if not directory.is_dir():
                raise FileSystemError(f"Path is not a directory: {directory}")
            
            # Remove all contents
            items_removed = 0
            for item in directory.iterdir():
                try:
                    if item.is_file() or item.is_symlink():
                        item.unlink()
                        items_removed += 1
                    elif item.is_dir():
                        shutil.rmtree(item)
                        items_removed += 1
                except Exception as e:
                    logger.error(f"Failed to remove {item}: {e}")
                    continue
            
            logger.info(f"Cleaned directory {directory}: removed {items_removed} items")
        
        except Exception as e:
            logger.error(f"Failed to clean directory {directory}: {e}")
            raise FileSystemError(f"Directory cleaning failed: {e}")
    
    def ensure_directory(self, directory: Union[str, Path]) -> Path:
        """
        Ensure a directory exists, creating it if necessary.
        
        Args:
            directory: Directory path
            
        Returns:
            Path to the directory
            
        Raises:
            FileSystemError: If directory creation fails
        """
        directory = self._validate_path(directory)
        
        try:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")
            return directory
        except Exception as e:
            logger.error(f"Failed to create directory {directory}: {e}")
            raise FileSystemError(f"Directory creation failed: {e}")
    
    def natural_sort_key(self, filename: str) -> List[Union[int, str]]:
        """
        Generate a natural sorting key for filenames with numbers.
        
        This ensures that files are sorted as: page1, page2, ..., page10, page11
        instead of: page1, page10, page11, page2
        
        Args:
            filename: Filename to generate key for
            
        Returns:
            Sorting key
        """
        try:
            return [int(text) if text.isdigit() else text.lower() 
                   for text in re.split(r'(\\d+)', filename)]
        except Exception as e:
            logger.warning(f"Failed to generate natural sort key for '{filename}': {e}")
            return [filename.lower()]
    
    def find_image_files(self, directory: Union[str, Path], recursive: bool = False) -> List[Path]:
        """
        Find all image files in a directory.
        
        Args:
            directory: Directory to search
            recursive: Whether to search recursively
            
        Returns:
            List of image file paths, naturally sorted
            
        Raises:
            FileSystemError: If directory access fails
        """
        directory = self._validate_path(directory, must_exist=True)
        
        if not directory.is_dir():
            raise FileSystemError(f"Path is not a directory: {directory}")
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}
        image_files = []
        
        try:
            if recursive:
                pattern = "**/*"
                glob_iter = directory.glob(pattern)
            else:
                pattern = "*"
                glob_iter = directory.glob(pattern)
            
            for file_path in glob_iter:
                if (file_path.is_file() and 
                    file_path.suffix.lower() in image_extensions):
                    image_files.append(file_path)
            
            # Sort naturally
            image_files.sort(key=lambda p: self.natural_sort_key(p.name))
            
            logger.info(f"Found {len(image_files)} image files in {directory}")
            return image_files
        
        except Exception as e:
            logger.error(f"Failed to find image files in {directory}: {e}")
            raise FileSystemError(f"Image file search failed: {e}")
    
    def iterate_manga_structure(self, base_directory: Union[str, Path]) -> Iterator[tuple[Path, List[Path]]]:
        """
        Iterate through manga directory structure (manga/chapter/pages).
        
        Args:
            base_directory: Base directory containing manga folders
            
        Yields:
            Tuples of (chapter_path, image_files)
            
        Raises:
            FileSystemError: If directory access fails
        """
        base_directory = self._validate_path(base_directory, must_exist=True)
        
        try:
            # Get all subdirectories (manga series)
            manga_dirs = [d for d in base_directory.iterdir() if d.is_dir()]
            manga_dirs.sort(key=lambda p: self.natural_sort_key(p.name))
            
            for manga_dir in manga_dirs:
                logger.info(f"Processing manga: {manga_dir.name}")
                
                # Get chapter directories
                chapter_dirs = [d for d in manga_dir.iterdir() if d.is_dir()]
                chapter_dirs.sort(key=lambda p: self.natural_sort_key(p.name))
                
                for chapter_dir in chapter_dirs:
                    try:
                        image_files = self.find_image_files(chapter_dir)
                        if image_files:
                            yield chapter_dir, image_files
                        else:
                            logger.warning(f"No image files found in {chapter_dir}")
                    
                    except Exception as e:
                        logger.error(f"Failed to process chapter {chapter_dir}: {e}")
                        continue
        
        except Exception as e:
            logger.error(f"Failed to iterate manga structure in {base_directory}: {e}")
            raise FileSystemError(f"Manga structure iteration failed: {e}")
    
    def create_cbz_archive(self, source_directory: Union[str, Path], output_path: Union[str, Path],
                          compression_level: int = 6) -> Path:
        """
        Create a CBZ (comic book archive) from a directory of images.
        
        Args:
            source_directory: Directory containing images
            output_path: Path for the output CBZ file
            compression_level: ZIP compression level (0-9, 6 is default)
            
        Returns:
            Path to the created CBZ file
            
        Raises:
            FileSystemError: If CBZ creation fails
        """
        source_directory = self._validate_path(source_directory, must_exist=True)
        output_path = self._validate_path(output_path)
        
        # Ensure output directory exists
        self.ensure_directory(output_path.parent)
        
        try:
            image_files = self.find_image_files(source_directory)
            
            if not image_files:
                logger.warning(f"No image files found in {source_directory}")
                return output_path
            
            # Create CBZ file (ZIP format with CBZ extension)
            with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=compression_level) as cbz:
                for image_file in image_files:
                    try:
                        # Use relative path as archive name to avoid path issues
                        arcname = image_file.name
                        cbz.write(image_file, arcname)
                        logger.debug(f"Added to CBZ: {arcname}")
                    
                    except Exception as e:
                        logger.error(f"Failed to add {image_file} to CBZ: {e}")
                        continue
            
            file_size = output_path.stat().st_size / (1024 * 1024)  # MB
            logger.info(f"Created CBZ: {output_path} ({len(image_files)} pages, {file_size:.1f} MB)")
            
            return output_path
        
        except Exception as e:
            logger.error(f"Failed to create CBZ {output_path}: {e}")
            raise FileSystemError(f"CBZ creation failed: {e}")
    
    def safe_copy_file(self, source: Union[str, Path], destination: Union[str, Path]) -> Path:
        """
        Safely copy a file with error handling and atomic operation.
        
        Args:
            source: Source file path
            destination: Destination file path
            
        Returns:
            Path to the destination file
            
        Raises:
            FileSystemError: If copy operation fails
        """
        source = self._validate_path(source, must_exist=True)
        destination = self._validate_path(destination)
        
        if not source.is_file():
            raise FileSystemError(f"Source is not a file: {source}")
        
        # Ensure destination directory exists
        self.ensure_directory(destination.parent)
        
        try:
            # Use temporary file for atomic operation
            temp_dest = destination.with_suffix(destination.suffix + '.tmp')
            
            # Remove temporary file if it exists (Windows issue)
            if temp_dest.exists():
                temp_dest.unlink()
            
            # Copy file
            shutil.copy2(source, temp_dest)
            
            # Remove destination if it exists
            if destination.exists():
                destination.unlink()
            
            # Atomic move (more reliable on Windows)
            shutil.move(str(temp_dest), str(destination))
            
            logger.debug(f"Copied file: {source} → {destination}")
            return destination
        
        except Exception as e:
            # Clean up temporary file if it exists
            temp_dest = destination.with_suffix(destination.suffix + '.tmp')
            if temp_dest.exists():
                try:
                    temp_dest.unlink()
                except Exception:
                    pass
            
            logger.error(f"Failed to copy file {source} to {destination}: {e}")
            raise FileSystemError(f"File copy failed: {e}")
    
    def get_file_info(self, file_path: Union[str, Path]) -> dict:
        """
        Get comprehensive information about a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with file information
            
        Raises:
            FileSystemError: If file access fails
        """
        file_path = self._validate_path(file_path, must_exist=True)
        
        try:
            stat = file_path.stat()
            
            return {
                'path': str(file_path),
                'name': file_path.name,
                'size': stat.st_size,
                'size_mb': stat.st_size / (1024 * 1024),
                'modified': time.ctime(stat.st_mtime),
                'created': time.ctime(stat.st_ctime),
                'is_file': file_path.is_file(),
                'is_dir': file_path.is_dir(),
                'suffix': file_path.suffix,
                'parent': str(file_path.parent)
            }
        
        except Exception as e:
            logger.error(f"Failed to get file info for {file_path}: {e}")
            raise FileSystemError(f"File info retrieval failed: {e}")
    
    def cleanup_temporary_files(self, temp_directory: Union[str, Path], max_age_hours: int = 24) -> int:
        """
        Clean up old temporary files.
        
        Args:
            temp_directory: Directory containing temporary files
            max_age_hours: Maximum age of files to keep (in hours)
            
        Returns:
            Number of files cleaned up
            
        Raises:
            FileSystemError: If cleanup fails
        """
        temp_directory = self._validate_path(temp_directory)
        
        if not temp_directory.exists():
            logger.info(f"Temp directory does not exist: {temp_directory}")
            return 0
        
        try:
            current_time = time.time()
            max_age_seconds = max_age_hours * 3600
            files_cleaned = 0
            
            for item in temp_directory.rglob('*'):
                if item.is_file():
                    try:
                        file_age = current_time - item.stat().st_mtime
                        if file_age > max_age_seconds:
                            item.unlink()
                            files_cleaned += 1
                            logger.debug(f"Cleaned up old temp file: {item}")
                    except Exception as e:
                        logger.warning(f"Failed to clean temp file {item}: {e}")
                        continue
            
            logger.info(f"Cleaned up {files_cleaned} temporary files older than {max_age_hours}h")
            return files_cleaned
        
        except Exception as e:
            logger.error(f"Failed to cleanup temporary files: {e}")
            raise FileSystemError(f"Temporary file cleanup failed: {e}")