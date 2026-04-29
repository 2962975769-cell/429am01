#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志管理模块
提供统一的日志记录接口，支持文件日志、控制台日志、日志轮转
"""

import logging
import sys
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Dict, Any
from contextlib import contextmanager
from datetime import datetime


class LogManager:
    _instances: Dict[str, 'LogManager'] = {}
    _root_configured: bool = False
    
    def __init__(self, name: str = "knowledge_notes"):
        self.name = name
        self.logger = logging.getLogger(name)
        self._configured = False
        
        if not LogManager._root_configured:
            self._setup_root_logger()
    
    @classmethod
    def get_logger(cls, name: str = "knowledge_notes") -> 'LogManager':
        if name not in cls._instances:
            cls._instances[name] = cls(name)
        return cls._instances[name]
    
    def _setup_root_logger(self):
        from .config import get_config
        config = get_config()
        log_config = config.logging
        
        root_logger = logging.getLogger()
        root_logger.setLevel(self._get_level(log_config.log_level))
        
        formatter = logging.Formatter(log_config.format_string)
        
        if log_config.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self._get_level(log_config.log_level))
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        
        if log_config.enable_file and log_config.log_file:
            try:
                log_path = Path(log_config.log_file)
                if not log_path.is_absolute():
                    log_path = Path(config.data_dir) / log_config.log_file
                
                file_handler = RotatingFileHandler(
                    log_path,
                    maxBytes=log_config.max_file_size_mb * 1024 * 1024,
                    backupCount=log_config.backup_count,
                    encoding='utf-8'
                )
                file_handler.setLevel(self._get_level(log_config.log_level))
                file_handler.setFormatter(formatter)
                root_logger.addHandler(file_handler)
                
                self.logger.info(f"日志文件初始化成功: {log_path}")
            except Exception as e:
                print(f"警告: 无法初始化日志文件: {e}")
        
        LogManager._root_configured = True
    
    def _get_level(self, level_str: str) -> int:
        level_map = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'WARN': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.CRITICAL,
            'FATAL': logging.CRITICAL
        }
        return level_map.get(level_str.upper(), logging.INFO)
    
    def debug(self, message: str, *args, **kwargs):
        self.logger.debug(message, *args, **kwargs)
    
    def info(self, message: str, *args, **kwargs):
        self.logger.info(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs):
        self.logger.warning(message, *args, **kwargs)
    
    def warn(self, message: str, *args, **kwargs):
        self.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, exc_info: bool = False, **kwargs):
        self.logger.error(message, *args, exc_info=exc_info, **kwargs)
    
    def exception(self, message: str, *args, **kwargs):
        self.logger.exception(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs):
        self.logger.critical(message, *args, **kwargs)
    
    @contextmanager
    def log_operation(self, operation_name: str, level: str = 'INFO'):
        log_level = self._get_level(level)
        start_time = datetime.now()
        
        self.logger.log(log_level, f"开始操作: {operation_name}")
        
        try:
            yield
            duration = (datetime.now() - start_time).total_seconds()
            self.logger.log(log_level, f"操作完成: {operation_name}，耗时: {duration:.3f}秒")
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            self.logger.error(
                f"操作失败: {operation_name}，耗时: {duration:.3f}秒，错误: {str(e)}",
                exc_info=True
            )
            raise
    
    def log_timing(self, operation_name: str):
        def decorator(func):
            def wrapper(*args, **kwargs):
                with self.log_operation(operation_name):
                    return func(*args, **kwargs)
            return wrapper
        return decorator
    
    def set_level(self, level: str):
        self.logger.setLevel(self._get_level(level))


def get_logger(name: str = "knowledge_notes") -> LogManager:
    return LogManager.get_logger(name)


def setup_logging():
    _ = LogManager.get_logger()


class NullLogger:
    def debug(self, *args, **kwargs): pass
    def info(self, *args, **kwargs): pass
    def warning(self, *args, **kwargs): pass
    def warn(self, *args, **kwargs): pass
    def error(self, *args, **kwargs): pass
    def exception(self, *args, **kwargs): pass
    def critical(self, *args, **kwargs): pass
    @contextmanager
    def log_operation(self, *args, **kwargs): yield
    def log_timing(self, *args, **kwargs): return lambda x: x


def get_null_logger() -> NullLogger:
    return NullLogger()
