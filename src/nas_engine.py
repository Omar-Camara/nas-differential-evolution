"""
Neural Architecture Search using Differential Evolution

This module implements automated neural network architecture discovery
through evolutionary optimization. The system automatically searches for
optimal network architectures within specified constraints.

Author: Omar Camara
Institution: Syracuse University
Date: December 2025
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import logging
import pickle
from tqdm import tqdm

logger = logging.getLogger(__name__)


class DynamicMLP(nn.Module):
    """
    Dynamic Multi-Layer Perceptron with configurable architecture.
    
    This class creates a neural network with a variable number of hidden layers,
    allowing for flexible architecture definitions during neural architecture search.
    
    Args:
        input_size (int): Number of input features
        hidden_layers (List[int]): List specifying neurons in each hidden layer
        output_size (int): Number of output classes (default: 2)
        dropout_rate (float): Dropout probability for regularization (default: 0.2)
        use_batch_norm (bool): Whether to use batch normalization (default: False)
    
    Example:
        >>> model = DynamicMLP(100, [64, 32], output_size=2)
        >>> x = torch.randn(10, 100)
        >>> output = model(x)
        >>> print(output.shape)  # torch.Size([10, 2])
        
    Attributes:
        network (nn.Sequential): The constructed neural network
        input_size (int): Stored input dimension
        hidden_layers (List[int]): Stored hidden layer configuration
    """
    
    def __init__(
        self, 
        input_size: int, 
        hidden_layers: List[int], 
        output_size: int = 2,
        dropout_rate: float = 0.2,
        use_batch_norm: bool = False
    ):
        super(DynamicMLP, self).__init__()
        
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.use_batch_norm = use_batch_norm
        
        # Build network architecture
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Kaiming initialization for ReLU."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)
    
    def get_num_parameters(self) -> int:
        """Calculate total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self) -> str:
        """String representation of the model."""
        return (f"DynamicMLP(input={self.input_size}, "
                f"hidden={self.hidden_layers}, "
                f"output={self.output_size}, "
                f"params={self.get_num_parameters():,})")


class NASEngine:
    """
    Neural Architecture Search Engine using Differential Evolution.
    
    This class implements a complete NAS pipeline that automatically discovers
    optimal neural network architectures through evolutionary optimization.
    
    The engine uses Differential Evolution (DE) to explore the architecture
    search space, training and evaluating candidate architectures to find
    the configuration that maximizes validation accuracy.
    
    Args:
        X_train (np.ndarray): Training features
        X_test (np.ndarray): Test features
        y_train (np.ndarray): Training labels
        y_test (np.ndarray): Test labels
        budget (int): Maximum total hidden neurons (default: 80)
        max_layers (int): Maximum network depth (default: 4)
        use_lr_scheduler (bool): Enable learning rate scheduling (default: True)
        save_checkpoints (bool): Save periodic checkpoints (default: True)
        checkpoint_dir (str): Directory for saving checkpoints
    
    Attributes:
        best_architecture (List[int]): Best architecture found during search
        best_accuracy (float): Validation accuracy of best architecture
        history (List[float]): Best accuracy per generation
        architecture_history (List[List[int]]): Architectures explored
        top_architectures (List[Dict]): Top-k architectures for ensemble
        evaluation_cache (Dict): Cached architecture evaluations
    
    Example:
        >>> nas = NASEngine(X_train, X_test, y_train, y_test, budget=80)
        >>> nas.run_search(pop_size=8, generations=8)
        >>> print(f"Best architecture: {nas.best_architecture}")
    """
    
    def __init__(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        budget: int = 80,
        max_layers: int = 4,
        use_lr_scheduler: bool = True,
        save_checkpoints: bool = True,
        checkpoint_dir: str = './checkpoints',
        device: str = 'auto'
    ):
        # Data
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train.ravel()
        self.y_test = y_test.ravel()
        self.input_size = X_train.shape[1]
        
        # Configuration
        self.budget = budget
        self.max_layers = max_layers
        self.use_lr_scheduler = use_lr_scheduler
        self.save_checkpoints = save_checkpoints
        self.checkpoint_dir = Path(checkpoint_dir)
        
        # Device setup
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Results tracking
        self.best_architecture = None
        self.best_accuracy = 0.0
        self.history = []
        self.architecture_history = []
        self.top_architectures = []
        self.evaluation_cache = {}
        
        # Setup
        if self.save_checkpoints:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self._create_validation_split()
        
        logger.info(f"NAS Engine initialized on {self.device}")
        logger.info(f"Configuration: budget={budget}, max_layers={max_layers}")
    
    def _create_validation_split(self):
        """Create stratified validation split from training data."""
        from sklearn.model_selection import train_test_split
        
        self.X_train_sub, self.X_val, self.y_train_sub, self.y_val = train_test_split(
            self.X_train, 
            self.y_train, 
            test_size=0.2, 
            random_state=42, 
            stratify=self.y_train
        )
        
        # Preload tensors to device
        self.X_train_sub_tensor = torch.FloatTensor(self.X_train_sub).to(self.device)
        self.y_train_sub_tensor = torch.LongTensor(self.y_train_sub).to(self.device)
        self.X_val_tensor = torch.FloatTensor(self.X_val).to(self.device)
        self.y_val_tensor = torch.LongTensor(self.y_val).to(self.device)
        
        logger.info(f"Validation split: {len(self.X_train_sub)} train, {len(self.X_val)} val")
    
    def encode_architecture(self, layers: List[int]) -> np.ndarray:
        """
        Encode architecture as fixed-length vector for DE optimization.
        
        Args:
            layers: List of layer sizes [layer1, layer2, ...]
            
        Returns:
            Fixed-length numpy array [num_layers, size1, size2, ...]
        """
        encoded = np.zeros(self.max_layers + 1)
        encoded[0] = len(layers)
        for i, size in enumerate(layers[:self.max_layers]):
            encoded[i + 1] = size
        return encoded
    
    def decode_architecture(self, encoded: np.ndarray) -> List[int]:
        """
        Decode vector to architecture list, enforcing budget constraint.
        
        Args:
            encoded: Encoded architecture vector
            
        Returns:
            List of layer sizes that respects budget
        """
        num_layers = max(1, min(int(round(encoded[0])), self.max_layers))
        layers = []
        
        # Extract layer sizes
        for i in range(num_layers):
            if i < len(encoded) - 1:
                layer_size = max(1, int(round(abs(encoded[i + 1]))))
                layers.append(layer_size)
        
        # Enforce budget constraint
        total = sum(layers)
        if total > self.budget:
            scale_factor = self.budget / total
            layers = [max(1, int(size * scale_factor)) for size in layers]
        
        # Distribute remaining budget
        remaining = self.budget - sum(layers)
        for i in range(remaining):
            layers[i % len(layers)] += 1
        
        return layers
    
    def train_architecture(
        self,
        architecture: List[int],
        max_epochs: int = 100,
        patience: int = 10,
        min_lr: float = 1e-6
    ) -> Tuple[float, Optional[DynamicMLP]]:
        """
        Train a single architecture and return its validation accuracy.
        
        Args:
            architecture: List of hidden layer sizes
            max_epochs: Maximum training epochs
            patience: Early stopping patience
            min_lr: Minimum learning rate threshold
            
        Returns:
            Tuple of (validation_accuracy, trained_model)
        """
        try:
            # Create model
            model = DynamicMLP(self.input_size, architecture).to(self.device)
            
            # Setup training
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(
                model.parameters(), 
                lr=0.001, 
                weight_decay=0.001
            )
            
            # Learning rate scheduler
            if self.use_lr_scheduler:
                scheduler = ReduceLROnPlateau(
                    optimizer, 
                    mode='min', 
                    factor=0.5, 
                    patience=5, 
                    min_lr=min_lr
                )
            
            # Training setup
            batch_size = 256
            best_val_loss = float('inf')
            best_val_acc = 0.0
            patience_counter = 0
            best_model_state = None
            
            train_dataset = TensorDataset(
                self.X_train_sub_tensor, 
                self.y_train_sub_tensor
            )
            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=True
            )
            
            # Training loop
            for epoch in range(max_epochs):
                # Training phase
                model.train()
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    
                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                
                # Validation phase
                model.eval()
                with torch.no_grad():
                    val_outputs = model(self.X_val_tensor)
                    val_loss = criterion(val_outputs, self.y_val_tensor)
                    val_pred = torch.argmax(val_outputs, dim=1)
                    val_acc = (val_pred == self.y_val_tensor).float().mean().item()
                
                # Update learning rate
                if self.use_lr_scheduler:
                    scheduler.step(val_loss)
                    current_lr = optimizer.param_groups[0]['lr']
                    
                    # Stop if learning rate too small
                    if current_lr < min_lr * 1.1:
                        break
                
                # Early stopping logic
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_state = model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
            
            # Restore best model
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            
            return best_val_acc, model
            
        except Exception as e:
            logger.error(f"Training error for {architecture}: {e}")
            return 0.0, None
    
    def evaluate_architecture(
        self, 
        encoded: np.ndarray, 
        num_trials: int = 2
    ) -> float:
        """
        Evaluate architecture fitness with caching.
        
        Args:
            encoded: Encoded architecture vector
            num_trials: Number of training trials to average
            
        Returns:
            Negative accuracy (for minimization in DE)
        """
        # Check cache to avoid redundant evaluations
        arch_tuple = tuple(encoded)
        if arch_tuple in self.evaluation_cache:
            return self.evaluation_cache[arch_tuple]
        
        architecture = self.decode_architecture(encoded)
        
        # Train multiple times for stability
        accuracies = []
        for _ in range(num_trials):
            acc, _ = self.train_architecture(architecture)
            accuracies.append(acc)
        
        avg_accuracy = np.mean(accuracies)
        
        # Fitness function components
        diversity_bonus = 0.005 * (len(architecture) - 1) if len(architecture) > 1 else 0
        
        balance_penalty = 0.0
        if len(architecture) > 1:
            coefficient_of_variation = np.std(architecture) / np.mean(architecture)
            if coefficient_of_variation > 1.5:
                balance_penalty = 0.01
        
        fitness = avg_accuracy + diversity_bonus - balance_penalty
        
        # Cache result
        self.evaluation_cache[arch_tuple] = -fitness
        
        # Track top performers
        self._update_top_architectures(architecture, avg_accuracy)
        
        return -fitness  # Negative for minimization
    
    def _update_top_architectures(
        self, 
        architecture: List[int], 
        accuracy: float, 
        top_k: int = 5
    ):
        """Maintain top-k architectures for ensemble learning."""
        self.top_architectures.append({
            'architecture': architecture.copy(),
            'accuracy': accuracy
        })
        self.top_architectures.sort(key=lambda x: x['accuracy'], reverse=True)
        self.top_architectures = self.top_architectures[:top_k]
    
    def run_search(
        self,
        pop_size: int = 20,
        max_generations: int = 25,
        F: float = 0.8,
        CR: float = 0.7,
        adaptive: bool = True
    ) -> Dict:
        """
        Execute Differential Evolution search for optimal architecture.
        
        This is the main entry point for running NAS. It implements the
        DE/rand/1 variant of Differential Evolution with optional adaptive
        parameter tuning.
        
        Args:
            pop_size: Population size (minimum 4)
            max_generations: Number of evolutionary generations
            F: Mutation factor, controls exploration (0.5-1.0)
            CR: Crossover probability (0.0-1.0)
            adaptive: Enable adaptive F parameter adjustment
            
        Returns:
            Dictionary containing search results and metadata
        """
        # Validate parameters
        pop_size = max(pop_size, 4)  # DE requires at least 4 individuals
        
        logger.info("=" * 80)
        logger.info("Starting Neural Architecture Search")
        logger.info(f"Configuration: pop={pop_size}, gen={max_generations}, F={F}, CR={CR}")
        logger.info("=" * 80)
        
        # Initialize population
        population = self._initialize_population(pop_size)
        
        # Evaluate initial population
        logger.info("Evaluating initial population...")
        fitness = np.array([
            self.evaluate_architecture(ind)
            for ind in tqdm(population, desc="Initial evaluation")
        ])
        
        # Track best individual
        best_idx = np.argmin(fitness)
        best_fitness = fitness[best_idx]
        best_individual = population[best_idx].copy()
        
        initial_arch = self.decode_architecture(best_individual)
        logger.info(f"Initial best: {initial_arch} -> accuracy={-best_fitness:.4f}")
        
        # Evolution loop
        import time
        start_time = time.time()
        improvements_per_generation = []
        
        for generation in tqdm(range(max_generations), desc="Evolving"):
            new_population = population.copy()
            improvements = 0
            
            # Adaptive parameter adjustment
            if adaptive and generation > 0:
                success_rate = improvements_per_generation[-1] / pop_size
                if success_rate < 0.1:  # Low success, increase exploration
                    F = min(1.0, F * 1.1)
                elif success_rate > 0.3:  # High success, increase exploitation
                    F = max(0.5, F * 0.9)
            
            # DE main loop
            for i in range(pop_size):
                # Select mutation candidates
                candidates = [j for j in range(pop_size) if j != i]
                if len(candidates) < 3:
                    continue
                
                a, b, c = np.random.choice(candidates, 3, replace=False)
                
                # Mutation: DE/rand/1
                mutant = population[a] + F * (population[b] - population[c])
                
                # Enforce bounds
                mutant[0] = np.clip(mutant[0], 1, self.max_layers)
                mutant[1:] = np.clip(mutant[1:], 1, self.budget)
                
                # Crossover
                cross_points = np.random.rand(len(mutant)) < CR
                if not np.any(cross_points):
                    cross_points[np.random.randint(len(mutant))] = True
                
                trial = np.where(cross_points, mutant, population[i])
                
                # Selection
                trial_fitness = self.evaluate_architecture(trial)
                if trial_fitness < fitness[i]:
                    new_population[i] = trial
                    fitness[i] = trial_fitness
                    improvements += 1
                    
                    if trial_fitness < best_fitness:
                        best_fitness = trial_fitness
                        best_individual = trial.copy()
            
            # Update population
            population = new_population
            improvements_per_generation.append(improvements)
            
            # Track progress
            self.history.append(-best_fitness)
            current_arch = self.decode_architecture(best_individual)
            self.architecture_history.append(current_arch.copy())
            
            # Save checkpoint
            if self.save_checkpoints and generation % 5 == 0:
                self._save_checkpoint(generation, best_individual, best_fitness)
            
            # Log progress
            if generation % 5 == 0:
                logger.info(
                    f"Generation {generation:2d}: {current_arch} -> "
                    f"{-best_fitness:.4f} (F={F:.2f}, improvements={improvements})"
                )
        
        # Finalize results
        self.best_architecture = self.decode_architecture(best_individual)
        self.best_accuracy = -best_fitness
        elapsed_time = time.time() - start_time
        
        logger.info("=" * 80)
        logger.info("Search complete!")
        logger.info(f"Best architecture: {self.best_architecture}")
        logger.info(f"Best accuracy: {self.best_accuracy:.4f}")
        logger.info(f"Time elapsed: {elapsed_time:.1f}s ({elapsed_time/60:.1f}m)")
        logger.info("=" * 80)
        
        return {
            'best_architecture': self.best_architecture,
            'best_accuracy': self.best_accuracy,
            'history': self.history,
            'architecture_history': self.architecture_history,
            'time_elapsed': elapsed_time,
            'evaluations': len(self.evaluation_cache)
        }
    
    def _initialize_population(self, pop_size: int) -> np.ndarray:
        """
        Initialize diverse population of architectures.
        
        Combines strategic preset architectures with random sampling
        to ensure good coverage of the search space.
        """
        population = []
        
        # Strategic preset architectures
        presets = [
            [self.budget],  # Single layer
            [self.budget // 2, self.budget // 2],  # Two equal
            [self.budget // 3] * 3,  # Three equal
            [int(self.budget * 0.6), int(self.budget * 0.4)],  # 60-40 split
            [int(self.budget * 0.5), int(self.budget * 0.3), int(self.budget * 0.2)],  # Decreasing
        ]
        
        for arch in presets:
            if sum(arch) <= self.budget and len(population) < pop_size:
                population.append(self.encode_architecture(arch))
        
        # Fill remaining with random architectures
        while len(population) < pop_size:
            num_layers = np.random.randint(1, self.max_layers + 1)
            
            if num_layers == 1:
                layers = [self.budget]
            else:
                # Random budget split
                splits = np.sort(np.random.randint(1, self.budget, num_layers - 1))
                splits = np.concatenate([[0], splits, [self.budget]])
                layers = [
                    max(1, splits[i + 1] - splits[i]) 
                    for i in range(len(splits) - 1)
                ]
            
            population.append(self.encode_architecture(layers))
        
        return np.array(population[:pop_size])
    
    def _save_checkpoint(
        self, 
        generation: int, 
        best_individual: np.ndarray, 
        best_fitness: float
    ):
        """Save search checkpoint for resumability."""
        checkpoint = {
            'generation': generation,
            'best_individual': best_individual,
            'best_fitness': best_fitness,
            'history': self.history,
            'architecture_history': self.architecture_history,
            'top_architectures': self.top_architectures
        }
        
        checkpoint_path = self.checkpoint_dir / f'checkpoint_gen_{generation}.pkl'
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)
        
        logger.debug(f"Checkpoint saved: {checkpoint_path}")
    
    def evaluate_final_model(self, num_trials: int = 5) -> Dict:
        """
        Comprehensive evaluation of best architecture on test set.
        
        Trains the best architecture multiple times with different random
        seeds to get robust performance estimates with confidence intervals.
        
        Args:
            num_trials: Number of independent training runs
            
        Returns:
            Dictionary containing comprehensive evaluation metrics
        """
        logger.info(f"Final evaluation with {num_trials} trials...")
        
        # Prepare test data
        X_train_tensor = torch.FloatTensor(self.X_train).to(self.device)
        y_train_tensor = torch.LongTensor(self.y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(self.X_test).to(self.device)
        y_test_tensor = torch.LongTensor(self.y_test).to(self.device)
        
        train_accuracies = []
        test_accuracies = []
        
        for trial in tqdm(range(num_trials), desc="Final evaluation"):
            # Train model
            _, model = self.train_architecture(
                self.best_architecture, 
                max_epochs=150
            )
            
            if model is None:
                continue
            
            # Evaluate
            model.eval()
            with torch.no_grad():
                train_pred = torch.argmax(model(X_train_tensor), dim=1)
                test_pred = torch.argmax(model(X_test_tensor), dim=1)
                
                train_acc = (train_pred == y_train_tensor).float().mean().item()
                test_acc = (test_pred == y_test_tensor).float().mean().item()
                
                train_accuracies.append(train_acc)
                test_accuracies.append(test_acc)
                
                if trial == 0:
                    final_predictions = test_pred.cpu().numpy()
                    final_model = model
        
        # Calculate metrics
        from sklearn.metrics import confusion_matrix, classification_report
        
        cm = confusion_matrix(self.y_test, final_predictions)
        
        results = {
            'architecture': self.best_architecture,
            'train_accuracy': float(np.mean(train_accuracies)),
            'test_accuracy': float(np.mean(test_accuracies)),
            'train_std': float(np.std(train_accuracies)),
            'test_std': float(np.std(test_accuracies)),
            'confusion_matrix': cm.tolist(),
            'num_parameters': final_model.get_num_parameters()
        }
        
        logger.info(f"Final results:")
        logger.info(f"  Architecture: {results['architecture']}")
        logger.info(f"  Test accuracy: {results['test_accuracy']:.4f} ± {results['test_std']:.4f}")
        logger.info(f"  Parameters: {results['num_parameters']:,}")
        
        return results
    
    def save_results(self, output_dir: str):
        """
        Save all search results to disk.
        
        Args:
            output_dir: Directory to save results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = {
            'best_architecture': self.best_architecture,
            'best_accuracy': float(self.best_accuracy),
            'history': [float(x) for x in self.history],
            'architecture_history': self.architecture_history,
            'top_architectures': self.top_architectures,
            'configuration': {
                'budget': self.budget,
                'max_layers': self.max_layers,
                'use_lr_scheduler': self.use_lr_scheduler
            }
        }
        
        results_file = output_path / 'search_results.json'
        import json
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_file}")


class RandomSearchBaseline:
    """
    Random Search baseline for comparison with Differential Evolution.
    
    Implements naive random sampling of architectures to establish
    that DE's performance improvements come from guided optimization
    rather than just evaluation budget.
    
    Args:
        nas_engine: NAS engine instance (for training infrastructure)
    """
    
    def __init__(self, nas_engine: NASEngine):
        self.nas_engine = nas_engine
        self.budget = nas_engine.budget
        self.max_layers = nas_engine.max_layers
        
        self.history = []
        self.architectures_tried = []
        self.best_architecture = None
        self.best_accuracy = 0.0
    
    def generate_random_architecture(self) -> List[int]:
        """Generate random architecture within budget constraints."""
        import random
        
        num_layers = random.randint(1, self.max_layers)
        
        if num_layers == 1:
            return [self.budget]
        
        # Random budget distribution
        remaining = self.budget
        layers = []
        
        for i in range(num_layers - 1):
            if remaining <= num_layers - i:
                size = 1
            else:
                max_size = remaining - (num_layers - i - 1)
                size = random.randint(1, max_size)
            layers.append(size)
            remaining -= size
        
        layers.append(remaining)
        random.shuffle(layers)  # Randomize order
        
        return layers
    
    def run_search(self, num_evaluations: int = 144) -> Dict:
        """
        Execute random search with specified evaluation budget.
        
        Args:
            num_evaluations: Total number of random architectures to evaluate
            
        Returns:
            Dictionary containing search results
        """
        logger.info("=" * 80)
        logger.info("Running Random Search Baseline")
        logger.info(f"Evaluations: {num_evaluations}")
        logger.info("=" * 80)
        
        import time
        start_time = time.time()
        
        for i in tqdm(range(num_evaluations), desc="Random search"):
            # Generate and evaluate random architecture
            architecture = self.generate_random_architecture()
            accuracy, _ = self.nas_engine.train_architecture(
                architecture, 
                max_epochs=100, 
                patience=10
            )
            
            self.architectures_tried.append(architecture)
            
            # Track best
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                self.best_architecture = architecture
            
            self.history.append(self.best_accuracy)
            
            if i % 20 == 0:
                logger.info(f"Eval {i}: Best = {self.best_accuracy:.4f} {self.best_architecture}")
        
        elapsed = time.time() - start_time
        
        logger.info("=" * 80)
        logger.info(f"Random search complete!")
        logger.info(f"Best: {self.best_architecture} -> {self.best_accuracy:.4f}")
        logger.info(f"Time: {elapsed:.1f}s ({elapsed/60:.1f}m)")
        logger.info("=" * 80)
        
        return {
            'best_architecture': self.best_architecture,
            'best_accuracy': self.best_accuracy,
            'history': self.history,
            'architectures_tried': self.architectures_tried,
            'time_elapsed': elapsed
        }


def load_uci_adult_data():
    """
    Load and preprocess UCI Adult Income dataset.
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from ucimlrepo import fetch_ucirepo
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    
    logger.info("Loading UCI Adult Income dataset...")
    
    # Fetch dataset
    adult = fetch_ucirepo(id=2)
    X = adult.data.features
    y = adult.data.targets
    
    # Feature selection
    selected_features = [
        'age', 'workclass', 'education-num', 'occupation',
        'relationship', 'race', 'sex', 'hours-per-week',
        'capital-gain', 'native-country'
    ]
    
    adult_data = X[selected_features].copy()
    adult_data['income'] = y['income'].apply(lambda x: 0 if x == '<=50K' else 1)
    
    # Preprocessing pipeline
    categorical_features = [
        'workclass', 'occupation', 'relationship', 
        'race', 'sex', 'native-country'
    ]
    numerical_features = [
        'age', 'education-num', 'hours-per-week', 'capital-gain'
    ]
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), 
         categorical_features)
    ])
    
    X_features = adult_data.drop('income', axis=1)
    y_target = adult_data['income'].values
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y_target, 
        test_size=0.2, 
        random_state=42, 
        stratify=y_target
    )
    
    # Apply preprocessing
    X_train_processed = preprocessor.fit_transform(X_train).toarray()
    X_test_processed = preprocessor.transform(X_test).toarray()
    
    logger.info(f"Data loaded: {X_train_processed.shape[0]:,} train, "
               f"{X_test_processed.shape[0]:,} test samples")
    logger.info(f"Features: {X_train_processed.shape[1]}")
    
    return (
        X_train_processed, 
        X_test_processed, 
        y_train.reshape(-1, 1), 
        y_test.reshape(-1, 1)
    )


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example usage
    print("Neural Architecture Search Engine")
    print("=" * 80)
    print("\nExample usage:")
    print("""
    from nas_engine import NASEngine, load_uci_adult_data
    
    # Load data
    X_train, X_test, y_train, y_test = load_uci_adult_data()
    
    # Create NAS engine
    nas = NASEngine(X_train, X_test, y_train, y_test, budget=80, max_layers=4)
    
    # Run search
    results = nas.run_search(pop_size=8, max_generations=8)
    
    # Evaluate final model
    final_results = nas.evaluate_final_model(num_trials=5)
    
    print(f"Best architecture: {final_results['architecture']}")
    print(f"Test accuracy: {final_results['test_accuracy']:.4f}")
    """)
