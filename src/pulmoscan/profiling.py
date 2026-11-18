
"""
Performance profiling utilities for comprehensive model optimization analysis.

This module provides core measurement functionality for PyTorch model performance
analysis without conducting the analysis itself. Includes timing measurements,
FLOPs calculation, memory profiling, and PyTorch profiler integration.

Designed for the PneumoniaMNIST binary classification project as part of Reference coursework.
Focuses on clinical deployment requirements where inference efficiency is critical.
"""

import platform
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import psutil

import numpy as np
from fvcore.nn import flop_count
from fvcore.nn.flop_count import _DEFAULT_SUPPORTED_OPS

import torch
import torch.nn as nn
import torch.profiler
from torch.cuda.amp import autocast


class PerformanceProfiler:
    """
    Comprehensive profiler for measuring and analyzing model performance metrics.
    
    Provides standardized methods for timing analysis, FLOPs calculation, memory profiling,
    and detailed operation breakdown. Designed for clinical AI applications where
    performance optimization is critical for deployment feasibility.
    
    Attributes:
        device: Target device for profiling ('cuda' or 'cpu')
        is_cuda: Boolean indicating if CUDA is being used
        use_amp: Whether to enable automatic mixed precision
    """
    
    def __init__(self, device: str = "auto", use_amp: bool = False) -> None:
        """
        Initialize the performance profiler with device and optimization settings.
        
        Args:
            device: Target device ('cuda', 'cpu', or 'auto' for automatic selection)
            use_amp: Enable automatic mixed precision for supported CUDA devices
        """
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        self.is_cuda = "cuda" in device.lower()
        self.use_amp = use_amp
        
    def profile_inference_time(self, model: nn.Module, input_tensor: torch.Tensor,
                            num_runs: int = 100, warmup_runs: int = 10) -> Dict[str, Union[float, int, Dict, None]]:
        """
        Profile comprehensive inference timing with single-sample and batch analysis.
        
        Measures both single-sample latency (critical for real-time clinical applications)
        and batch processing efficiency. Includes statistical analysis with percentiles
        and efficiency metrics for deployment planning.
        
        Args:
            model: PyTorch model to profile
            input_tensor: Input tensor with any batch size for profiling
            num_runs: Number of timing measurements for statistical accuracy
            warmup_runs: Number of warmup iterations to stabilize performance
            
        Returns:
            Comprehensive timing dictionary containing:
                - Single-sample metrics: mean_ms, std_ms, min_ms, max_ms, etc.
                - Batch metrics: batch_total_ms, batch_efficiency, throughput
                - Statistical analysis: p95_ms, p99_ms for SLA planning
                - Detailed breakdowns for both single and batch processing
        
        Example:
            >>> profiler = PerformanceProfiler(device='cuda', use_amp=True)
            >>> model = create_baseline_model()
            >>> input_tensor = torch.randn(8, 3, 224, 224)
            >>> results = profiler.profile_inference_time(model, input_tensor)
            >>> print(f"Single sample latency: {results['single_sample_ms']:.2f}ms")
        """
        model.eval()
        input_tensor = input_tensor.to(self.device)
        original_batch_size = input_tensor.size(0)
        
        def _time_inference(input_data: torch.Tensor, runs: int = num_runs) -> np.ndarray:
            """Internal helper function for precise timing measurements."""
            times = []
            
            # Warmup phase - essential for performance stabilization
            with torch.no_grad():
                for _ in range(warmup_runs):
                    if self.is_cuda:
                        torch.cuda.synchronize()  # Ensure operations complete
                    _ = call_model(model, input_data, self.use_amp)
                    if self.is_cuda:
                        torch.cuda.synchronize()
            
            # Actual timing measurements
            with torch.no_grad():
                for _ in range(runs):
                    if self.is_cuda:
                        torch.cuda.synchronize()
                    
                    start_time = time.perf_counter()
                    output = call_model(model, input_data, self.use_amp)
                    
                    if self.is_cuda:
                        torch.cuda.synchronize()  # Critical for accurate GPU timing
                    
                    end_time = time.perf_counter()
                    times.append((end_time - start_time) * 1000)  # Convert to milliseconds
            
            return np.array(times)
        
        # Measure true single-sample latency (batch_size=1)
        single_input = input_tensor[:1]
        single_times = _time_inference(single_input)
        
        # Measure batch latency if original batch_size > 1
        if original_batch_size > 1:
            batch_times = _time_inference(input_tensor)
        else:
            batch_times = single_times  # Same measurement for batch_size=1
        
        # Calculate comprehensive statistical metrics
        single_stats = {
            'mean': float(np.mean(single_times)),
            'std': float(np.std(single_times)),
            'min': float(np.min(single_times)),
            'max': float(np.max(single_times)),
            'median': float(np.median(single_times)),
            'p95': float(np.percentile(single_times, 95)),  # Critical for SLA planning
            'p99': float(np.percentile(single_times, 99))   # Worst-case performance
        }
        
        batch_stats = {
            'mean': float(np.mean(batch_times)),
            'std': float(np.std(batch_times)),
            'min': float(np.min(batch_times)),
            'max': float(np.max(batch_times)),
            'median': float(np.median(batch_times)),
            'p95': float(np.percentile(batch_times, 95)),
            'p99': float(np.percentile(batch_times, 99))
        }
        
        # Calculate batch processing efficiency (how much batching helps)
        batch_efficiency = single_stats['mean'] / (batch_stats['mean'] / original_batch_size) if original_batch_size > 1 else 1.0
        
        return {
            # Primary metrics (backward compatibility)
            'mean_ms': single_stats['mean'],
            'std_ms': single_stats['std'],
            'min_ms': single_stats['min'],
            'max_ms': single_stats['max'],
            'median_ms': single_stats['median'],
            'p95_ms': single_stats['p95'],
            'p99_ms': single_stats['p99'],
            'single_sample_ms': single_stats['mean'],
            'throughput_samples_per_sec': 1000 / single_stats['mean'],
            
            # Batch processing analysis
            'batch_size': original_batch_size,
            'batch_total_ms': batch_stats['mean'],
            'batch_per_sample_ms': batch_stats['mean'] / original_batch_size,
            'batch_throughput_samples_per_sec': original_batch_size * 1000 / batch_stats['mean'],
            'batch_efficiency': batch_efficiency,
            
            # Detailed statistical breakdowns
            'single_sample_stats': single_stats,
            'batch_stats': batch_stats if original_batch_size > 1 else None,
        }

    def profile_flops(self, model: nn.Module, input_tensor: torch.Tensor, 
                     memory_format: torch.memory_format = torch.preserve_format) -> Dict[str, Any]:
        """
        Profile Floating Point Operations (FLOPs) with detailed module breakdown.
        
        Calculates computational complexity in GFLOPS (billion floating point operations)
        and provides per-module analysis for optimization targeting. Essential for
        understanding computational requirements and deployment feasibility.
        
        Args:
            model: PyTorch model to analyze
            input_tensor: Representative input tensor for FLOP calculation
            memory_format: Memory layout format for tensor operations
            
        Returns:
            Dictionary containing:
                - total_gflops: Total computational load in GFLOPS
                - gflops_per_sample: GFLOPS per individual sample
                - module_breakdown_gflops: Per-module FLOP analysis
                - module_percentage: Relative computational load per module
                - supported_ops_count: Number of successfully profiled operations
        
        Note:
            Some custom operations may not be supported by fvcore and will not
            contribute to the FLOP count. Check supported_ops_count for coverage.
            
        Example:
            >>> profiler = PerformanceProfiler()
            >>> model = create_baseline_model()
            >>> input_tensor = torch.randn(1, 3, 224, 224)
            >>> flop_results = profiler.profile_flops(model, input_tensor)
            >>> print(f"Model complexity: {flop_results['gflops_per_sample']:.2f} GFLOPS/sample")
        """
        try:
            model.eval()
            input_tensor = input_tensor.to(self.device, memory_format=memory_format)
            batch_size = input_tensor.size(0)
            
            # Calculate FLOPs with comprehensive module breakdown
            with torch.no_grad():
                flops_dict, _ = flop_count(
                    model, 
                    (input_tensor,),
                    supported_ops=_DEFAULT_SUPPORTED_OPS
                )
                
                # Process and organize module breakdown
                module_flops = {}
                total_flops = 0
                
                for module_name, flops in flops_dict.items():
                    if flops > 0:  # Only include modules with computational load
                        module_flops[module_name] = flops
                        total_flops += flops
                
                # Sort modules by computational load for optimization prioritization
                sorted_modules = dict(sorted(module_flops.items(), 
                                           key=lambda x: x[1], reverse=True))
            
            # Calculate per-sample metrics (critical for deployment planning)
            flops_per_sample = total_flops / batch_size if batch_size > 0 else total_flops
            
            # Calculate percentage breakdown for top computational modules
            percentage_breakdown = {}
            if total_flops > 0:
                percentage_breakdown = {
                    name: (flops / total_flops) * 100 
                    for name, flops in list(sorted_modules.items())[:10]  # Top 10 modules
                }
            
            result = {
                'total_gflops': total_flops,
                'gflops_per_sample': flops_per_sample,
                'batch_size': batch_size,
                'module_breakdown_gflops': sorted_modules,
                'module_percentage': percentage_breakdown,
                'supported_ops_count': len([f for f in flops_dict.values() if f > 0])
            }
            
            return result
            
        except Exception as e:
            return {
                'error': f'FLOPs calculation failed: {str(e)}',
                'suggestion': 'Try with a simpler model or check if all operations are supported'
            }
    
    def profile_memory_usage(self, model: nn.Module, input_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        Profile memory usage during model inference.
        
        Provides detailed memory analysis including model parameters, activations,
        and peak memory consumption. Critical for deployment planning and batch
        size optimization in resource-constrained environments.
        
        Args:
            model: PyTorch model to profile
            input_tensor: Representative input for memory profiling
            
        Returns:
            Dictionary containing:
                - baseline_memory_mb: Initial memory usage
                - peak_memory_mb: Maximum memory during inference
                - memory_increase_mb: Additional memory required for inference
                - component_breakdown: Detailed breakdown of memory consumers
        
        Note:
            Only available for CUDA devices. Memory profiling helps optimize
            batch sizes and identify memory bottlenecks for deployment.
            
        Example:
            >>> profiler = PerformanceProfiler(device='cuda')
            >>> memory_results = profiler.profile_memory_usage(model, input_tensor)
            >>> print(f"Peak memory: {memory_results['peak_memory_mb']:.1f} MB")
        """
        if not self.is_cuda:
            return {'error': 'GPU memory profiling only available with CUDA'}
        
        try:
            # Reset memory statistics for clean measurement
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            
            # Measure baseline memory usage
            baseline_memory = torch.cuda.memory_allocated() / (1024 * 1024)  # Convert to MB
            
            model.eval()
            with torch.no_grad():
                output = call_model(model, input_tensor, self.use_amp)
                if self.is_cuda:
                    torch.cuda.synchronize()
                
                # Capture peak memory during inference
                peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)
                current_memory = torch.cuda.memory_allocated() / (1024 * 1024)
                
                # Calculate memory component breakdown for optimization insights
                model_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
                input_memory = input_tensor.numel() * input_tensor.element_size() / (1024 * 1024)
                output_memory = output.numel() * output.element_size() / (1024 * 1024)
                activation_memory = peak_memory - baseline_memory - input_memory
            
            return {
                'baseline_memory_mb': baseline_memory,
                'peak_memory_mb': peak_memory,
                'current_memory_mb': current_memory,
                'memory_increase_mb': peak_memory - baseline_memory,
                'component_breakdown': {
                    'model_parameters_mb': model_memory,
                    'input_tensor_mb': input_memory,
                    'output_tensor_mb': output_memory,
                    'activations_mb': activation_memory
                }
            }
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                return {'error': 'Out of memory during profiling'}
            else:
                return {'error': f'Memory profiling failed: {str(e)}'}
    
    def profile_with_pytorch_profiler(self, model: nn.Module, input_tensor: torch.Tensor,
                                     num_steps: int = 10) -> Dict[str, Any]:
        """
        Enhanced PyTorch profiler for detailed operation-level performance analysis.
        
        Provides granular breakdown of computational operations, identifying
        performance bottlenecks and optimization opportunities. Essential for
        understanding where model optimization efforts should be focused.
        
        Args:
            model: PyTorch model to profile
            input_tensor: Representative input tensor
            num_steps: Number of profiling steps for statistical accuracy
            
        Returns:
            Dictionary containing:
