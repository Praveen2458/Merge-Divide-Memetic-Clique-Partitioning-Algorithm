import random
import time
import copy
import numpy as np
import sys
import time
import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QPushButton, QLabel, QSpinBox, QDoubleSpinBox, QFileDialog, 
                            QProgressBar, QTextEdit, QTabWidget, QGridLayout, QGroupBox,
                            QSplitter, QScrollArea)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread


class MDMCP:
    """
    MDMCP: Merge-Divide Memetic Clique Partitioning Algorithm
    
    A hybrid evolutionary algorithm designed to solve large-scale clique partitioning problems efficiently.
    """
    
    def __init__(self, weights, population_size=10, cutoff_time=60, 
                 theta_size=0.1, theta_cool=0.95, theta_minper=0.01):
        """
        Initialize the MDMCP algorithm.
        
        Parameters:
        -----------
        weights : 2D numpy array or list of lists
            Edge weights of the complete graph
        population_size : int
            Size of the population
        cutoff_time : int
            Time limit in seconds
        theta_size : float
            Parameter controlling the number of iterations in SALO
        theta_cool : float
            Parameter controlling the cooling rate in SALO
        theta_minper : float
            Parameter controlling the minimum acceptance rate in SALO
        """
        self.weights = np.array(weights)
        self.n = len(weights)  # Number of vertices
        self.p = population_size
        self.cutoff_time = cutoff_time
        self.population = []
        self.best_solution = None
        self.best_fitness = float('-inf')
        
        # SALO parameters
        self.theta_size = theta_size
        self.theta_cool = theta_cool
        self.theta_minper = theta_minper
        
    def calc_fitness(self, partition):
        """
        Calculate the fitness of a partition.
        
        Parameters:
        -----------
        partition : list of lists
            Each inner list represents a subset/clique in the partition
            
        Returns:
        --------
        float : The sum of edge weights within all cliques
        """
        fitness = 0
        for subset in partition:
            if len(subset) <= 1:
                continue
            for i in range(len(subset)):
                for j in range(i+1, len(subset)):
                    u, v = subset[i], subset[j]
                    fitness += self.weights[u][v]
        return fitness
    
    def calculate_distance(self, partition_a, partition_b):
        """
        Calculate the distance between two partitions.
        
        Definition 1: The distance between two partitions is the minimum number of vertices
        that need to be displaced between subsets of Pa so that the resulting partition 
        becomes the same as Pb.
        
        Parameters:
        -----------
        partition_a, partition_b : list of lists
            Each partition is represented as a list of subsets, where each subset is a list of vertices
            
        Returns:
        --------
        int : The distance between the two partitions
        """
        # Create a mapping dictionary for partition_b
        partition_b_map = {}
        for i, subset in enumerate(partition_b):
            for vertex in subset:
                partition_b_map[vertex] = i
        
        # Calculate the distance
        distance = 0
        for subset_a in partition_a:
            # Count vertices that need to be displaced
            subset_map = {}
            for vertex in subset_a:
                subset_id = partition_b_map[vertex]
                if subset_id in subset_map:
                    subset_map[subset_id] += 1
                else:
                    subset_map[subset_id] = 1
            
            # The vertices in the largest matching subset don't need to be displaced
            if subset_map:
                max_match = max(subset_map.values())
                distance += len(subset_a) - max_match
            else:
                distance += len(subset_a)
        
        return distance
    
    def is_identical(self, partition_a, partition_b):
        """
        Check if two partitions are identical.
        
        Definition 2: Two partitions are identical if their distance is 0.
        
        Parameters:
        -----------
        partition_a, partition_b : list of lists
            Partitions to compare
            
        Returns:
        --------
        bool : True if partitions are identical, False otherwise
        """
        return self.calculate_distance(partition_a, partition_b) == 0
    
    def initialize_population(self):
        """
        Initialize the population with p different partitions.
        
        Each partition starts as a trivial partition where each vertex forms its own subset.
        Then SALO is applied p times to create diverse initial solutions.
        """
        # Create a trivial partition where each vertex forms its own subset
        trivial_partition = [[i] for i in range(self.n)]
        
        self.population = []
        while len(self.population) < self.p:
            # Create a new solution by applying SALO to the trivial partition
            new_solution = copy.deepcopy(trivial_partition)
            new_solution = self.salo(new_solution)
            
            # Check if the new solution is unique
            is_unique = True
            for existing_solution in self.population:
                if self.is_identical(new_solution, existing_solution[0]):
                    is_unique = False
                    break
            
            if is_unique:
                fitness = self.calc_fitness(new_solution)
                self.population.append((new_solution, fitness))
                
                # Update best solution if needed
                if fitness > self.best_fitness:
                    self.best_fitness = fitness
                    self.best_solution = copy.deepcopy(new_solution)
    
    def update_population(self, offspring, offspring_fitness):
        """
        Update the population with a new offspring.
        
        The population is updated each time an offspring solution is generated.
        If the offspring is identical to any individual in the population, it is dropped.
        Otherwise, if the population is not full, the offspring is inserted.
        If the population is full, the offspring replaces the worst solution if it's better.
        
        Parameters:
        -----------
        offspring : list of lists
            The offspring partition
        offspring_fitness : float
            The fitness of the offspring
        """
        # Check if offspring is identical to any existing solution
        for solution, _ in self.population:
            if self.is_identical(offspring, solution):
                return
        
        # If population is not full, insert the offspring
        if len(self.population) < self.p:
            self.population.append((offspring, offspring_fitness))
        else:
            # Find the worst solution
            worst_idx = 0
            worst_fitness = self.population[0][1]
            for i, (_, fitness) in enumerate(self.population):
                if fitness < worst_fitness:
                    worst_idx = i
                    worst_fitness = fitness
            
            # Replace worst solution if offspring is better
            if offspring_fitness > worst_fitness:
                self.population[worst_idx] = (offspring, offspring_fitness)
        
        # Update best solution if needed
        if offspring_fitness > self.best_fitness:
            self.best_fitness = offspring_fitness
            self.best_solution = copy.deepcopy(offspring)
    
    def classify_edge(self, edge, partition_a, partition_b):
        """
        Classify an edge according to Definition 3.
        
        Grouping Edge: If u and v are in the same subset in both parent solutions.
        Separating Edge: If u and v are in two different subsets in both parent solutions.
        Undetermined Gene: All other cases.
        
        Parameters:
        -----------
        edge : tuple (u, v)
            The edge to classify
        partition_a, partition_b : list of lists
            The parent partitions
            
        Returns:
        --------
        str : 'grouping', 'separating', or 'undetermined'
        """
        u, v = edge
        
        # Find which subset contains u and v in partition_a
        u_subset_a = None
        v_subset_a = None
        for i, subset in enumerate(partition_a):
            if u in subset:
                u_subset_a = i
            if v in subset:
                v_subset_a = i
        
        # Find which subset contains u and v in partition_b
        u_subset_b = None
        v_subset_b = None
        for i, subset in enumerate(partition_b):
            if u in subset:
                u_subset_b = i
            if v in subset:
                v_subset_b = i
        
        if u_subset_a == v_subset_a and u_subset_b == v_subset_b:
            return 'grouping'
        elif u_subset_a != v_subset_a and u_subset_b != v_subset_b:
            return 'separating'
        else:
            return 'undetermined'
    
    def merge_divide_crossover(self, parent_a, parent_b):
        """
        Implement the Merge-Divide Crossover (MDX) operator.
        
        MDX applies a technique that:
        1. Simplifies the input complete graph into an auxiliary incomplete graph of smaller size
        2. Ensures that any clique cover of the resulting incomplete graph can directly produce
           a valid offspring solution that inherits the selected edges
        
        Parameters:
        -----------
        parent_a, parent_b : list of lists
            Parent partitions
            
        Returns:
        --------
        list of lists : Offspring partition
        """
        # Create a list of all possible edges
        edges = [(u, v) for u in range(self.n) for v in range(u+1, self.n)]
        
        # Randomly shuffle edges for sampling
        random.shuffle(edges)
        
        # Sample a subset of edges to process
        sample_size = min(len(edges), self.n * 5)  # Arbitrary sample size
        sampled_edges = edges[:sample_size]
        
        # Initialize auxiliary graph - start with size for original vertices
        # We'll expand this as needed when creating merged vertices
        aux_graph = [set() for _ in range(self.n)]
        merged_vertices = set()
        vertex_mapping = {i: i for i in range(self.n)}  # Maps original vertices to compressed vertices
        next_vertex_id = self.n
        
        # Process each edge
        for u, v in sampled_edges:
            edge_type = self.classify_edge((u, v), parent_a, parent_b)
            
            if edge_type == 'grouping':
                # If either vertex has already been merged, skip
                if u in merged_vertices or v in merged_vertices:
                    continue
                
                # Merge vertices u and v
                merged_vertices.add(u)
                merged_vertices.add(v)
                
                # Create a new vertex that represents the merged pair
                new_vertex = next_vertex_id
                next_vertex_id += 1
                
                # Expand aux_graph to accommodate the new vertex
                aux_graph.append(set())
                
                # Update vertex mapping
                vertex_mapping[u] = new_vertex
                vertex_mapping[v] = new_vertex
                
            elif edge_type == 'separating':
                # Add a constraint that u and v must be in different subsets
                mapped_u = vertex_mapping[u]
                mapped_v = vertex_mapping[v]
                
                # Ensure aux_graph is large enough to accommodate all vertex IDs
                max_id = max(mapped_u, mapped_v)
                while len(aux_graph) <= max_id:
                    aux_graph.append(set())
                    
                aux_graph[mapped_u].add(mapped_v)
                aux_graph[mapped_v].add(mapped_u)
        
        # Apply GreedyCC to find a clique cover
        clique_cover = self.greedy_cc(aux_graph)
        
        # Map the clique cover back to the original vertices
        offspring = [[] for _ in range(len(clique_cover))]
        
        # Create a reverse mapping from compressed vertices to original vertices
        reverse_mapping = {}
        for orig, comp in vertex_mapping.items():
            if comp not in reverse_mapping:
                reverse_mapping[comp] = []
            reverse_mapping[comp].append(orig)
        
        # Fill offspring with original vertices
        for i, clique in enumerate(clique_cover):
            for comp_vertex in clique:
                if comp_vertex in reverse_mapping:
                    offspring[i].extend(reverse_mapping[comp_vertex])
        
        # Remove empty subsets
        offspring = [subset for subset in offspring if subset]
        
        return offspring
    
    def greedy_cc(self, graph):
        """
        GreedyCC (Greedy Clique Cover) algorithm.
        
        Creates a clique cover of an undirected graph.
        A clique cover is a partition of the vertex set such that the vertices
        in each subset are pairwise adjacent (i.e., each subset is a clique).
        
        Parameters:
        -----------
        graph : list of sets
            The graph represented as adjacency lists
            
        Returns:
        --------
        list of lists : A clique cover of the graph
        """
        n = len(graph)
        unprocessed = set(range(n))
        clique_cover = []
        
        while unprocessed:
            # Start a new clique with an unprocessed vertex
            start_vertex = next(iter(unprocessed))  # Use next() to get an element from set
            unprocessed.remove(start_vertex)
            current_clique = [start_vertex]
            
            # Find vertices that can be added to the current clique
            candidates = unprocessed.copy()
            for vertex in current_clique:
                # Use set difference operator instead of subtraction
                candidates = candidates - graph[vertex]  # Remove non-adjacent vertices
            
            # Add compatible vertices to the current clique
            while candidates:
                # Select a random candidate
                vertex = next(iter(candidates))  # Use next() to get an element from set
                candidates.remove(vertex)
                current_clique.append(vertex)
                unprocessed.remove(vertex)
                
                # Update candidates
                new_candidates = set()
                for v in candidates:
                    if v not in graph[vertex]:  # Check if vertex is not adjacent
                        new_candidates.add(v)
                candidates = new_candidates
            
            clique_cover.append(current_clique)
        
        return clique_cover
    
    def find_best_target_subset(self, partition, vertex):
        """
        Find the best target subset for a vertex.
        
        Parameters:
        -----------
        partition : list of lists
            Current partition
        vertex : int
            The vertex to be reallocated
            
        Returns:
        --------
        int or None : Index of the best target subset, or None for a new subset
        float : The improvement in objective value
        """
        # Find the current subset of the vertex
        current_subset_idx = None
        for i, subset in enumerate(partition):
            if vertex in subset:
                current_subset_idx = i
                break
        
        if current_subset_idx is None:
            # Vertex not found in any subset
            return None, 0
        
        current_subset = partition[current_subset_idx]
        
        # Calculate the current contribution of the vertex
        current_contribution = 0
        for other_vertex in current_subset:
            if other_vertex != vertex:
                current_contribution += self.weights[vertex][other_vertex]
        
        # Try moving the vertex to each existing subset (including empty set)
        best_improvement = -current_contribution  # Improvement if moved to a new empty subset
        best_target_idx = None  # None indicates a new subset
        
        for target_idx, target_subset in enumerate(partition):
            if target_idx == current_subset_idx:
                continue
            
            # Calculate the new contribution if moved to this subset
            new_contribution = 0
            for other_vertex in target_subset:
                new_contribution += self.weights[vertex][other_vertex]
            
            # Calculate improvement
            improvement = new_contribution - current_contribution
            if improvement > best_improvement:
                best_improvement = improvement
                best_target_idx = target_idx
        
        return best_target_idx, best_improvement
    
    def reallocate(self, partition, vertex, target_subset):
        """
        Reallocate a vertex to a new subset.
        
        Parameters:
        -----------
        partition : list of lists
            Current partition
        vertex : int
            The vertex to be reallocated
        target_subset : int or None
            Index of the target subset, or None for a new subset
            
        Returns:
        --------
        list of lists : New partition after reallocation
        """
        # Create a deep copy of the partition
        new_partition = copy.deepcopy(partition)
        
        # Find and remove the vertex from its current subset
        for i, subset in enumerate(new_partition):
            if vertex in subset:
                subset.remove(vertex)
                
                # If subset becomes empty, remove it
                if not subset:
                    new_partition.pop(i)
                break
        
        # Add the vertex to the target subset
        if target_subset is None:
            # Create a new subset
            new_partition.append([vertex])
        else:
            # Adjust target_subset index if subsets were removed
            actual_idx = target_subset
            if target_subset >= len(new_partition):
                actual_idx = len(new_partition)
                new_partition.append([])
            new_partition[actual_idx].append(vertex)
        
        return new_partition
    
    def salo(self, initial_solution, initial_temp=100):
        """
        SALO (Simulated Annealing Local Optimization) algorithm.
        
        Parameters:
        -----------
        initial_solution : list of lists
            Initial partition
        initial_temp : float
            Initial temperature for simulated annealing
            
        Returns:
        --------
        list of lists : Optimized partition
        """
        # Initialize
        current_solution = copy.deepcopy(initial_solution)
        current_fitness = self.calc_fitness(current_solution)
        best_solution = copy.deepcopy(current_solution)
        best_fitness = current_fitness
        
        T = initial_temp
        
        # For tracking acceptance rate
        consecutive_low_acceptance_rounds = 0
        
        # Main SALO loop
        while consecutive_low_acceptance_rounds < 5:
            num_iterations = int(self.n * len(current_solution) * self.theta_size)
            num_iterations = max(num_iterations, 1)  # Ensure at least one iteration
            
            moves_accepted = 0
            moves_attempted = 0
            
            # Inner iteration loop
            for _ in range(num_iterations):
                # Select a random vertex
                all_vertices = []
                for subset in current_solution:
                    all_vertices.extend(subset)
                
                if not all_vertices:
                    break
                
                vertex = random.choice(all_vertices)
                
                # Find the best set for this vertex
                best_target_subset, improvement = self.find_best_target_subset(current_solution, vertex)
                
                # Create the new solution by reallocating the vertex
                new_solution = self.reallocate(current_solution, vertex, best_target_subset)
                new_fitness = current_fitness + improvement
                
                moves_attempted += 1
                
                # Determine whether to accept the move
                if improvement > 0:
                    # Always accept improving moves
                    accept = True
                else:
                    # Accept non-improving moves with probability e^(improvement/T)
                    # This is the formula from equation (2) in the paper
                    accept_prob = np.exp(improvement / T)
                    accept = random.random() < accept_prob
                
                if accept:
                    current_solution = new_solution
                    current_fitness = new_fitness
                    moves_accepted += 1
                    
                    # Update best solution if needed
                    if current_fitness > best_fitness:
                        best_solution = copy.deepcopy(current_solution)
                        best_fitness = current_fitness
            
            # Calculate acceptance rate for this round
            acceptance_rate = moves_accepted / max(moves_attempted, 1)
            
            # Check if acceptance rate is below threshold
            if acceptance_rate < self.theta_minper:
                consecutive_low_acceptance_rounds += 1
            else:
                consecutive_low_acceptance_rounds = 0
            
            # Cool down temperature
            T *= self.theta_cool
        
        return best_solution
    
    def solve(self):
        """
        Main algorithm to solve the clique partitioning problem.
        
        Returns:
        --------
        tuple (list of lists, float) : Best partition and its fitness
        """
        start_time = time.time()
        
        # Initialize population
        self.initialize_population()
        
        # Main loop
        while time.time() - start_time < self.cutoff_time:
            # Check if population has at least 2 solutions
            if len(self.population) < 2:
                break
                
            # Select two parent solutions randomly
            idx1, idx2 = random.sample(range(len(self.population)), 2)
            parent_a, _ = self.population[idx1]
            parent_b, _ = self.population[idx2]
            
            # Apply MDX to generate an offspring
            offspring = self.merge_divide_crossover(parent_a, parent_b)
            
            # Improve offspring using SALO
            offspring = self.salo(offspring)
            
            # Calculate fitness
            offspring_fitness = self.calc_fitness(offspring)
            
            # Update population
            self.update_population(offspring, offspring_fitness)
        
        return self.best_solution, self.best_fitness



class MDMCPRunner(QThread):
    """Thread to run the MDMCP algorithm without freezing the GUI"""
    update_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal(dict)
    
    def __init__(self, weights, population_size, cutoff_time, theta_size, theta_cool, theta_minper):
        super().__init__()
        self.weights = weights
        self.population_size = population_size
        self.cutoff_time = cutoff_time
        self.theta_size = theta_size
        self.theta_cool = theta_cool
        self.theta_minper = theta_minper
        
        # Create the MDMCP instance with a modified update_population method that emits signals
        self.mdmcp = MDMCP(
            weights=self.weights,
            population_size=self.population_size,
            cutoff_time=self.cutoff_time,
            theta_size=self.theta_size,
            theta_cool=self.theta_cool,
            theta_minper=self.theta_minper
        )
        
        # Override the update_population method to send signals
        original_update_population = self.mdmcp.update_population
        
        def patched_update_population(offspring, offspring_fitness):
            original_update_population(offspring, offspring_fitness)
            # Emit signal with current state
            self.update_signal.emit({
                'best_fitness': self.mdmcp.best_fitness,
                'best_solution': self.mdmcp.best_solution,
                'population': [(sol, fit) for sol, fit in self.mdmcp.population],
                'elapsed_time': time.time() - self.start_time
            })
        
        self.mdmcp.update_population = patched_update_population
        
    def run(self):
        self.start_time = time.time()
        best_solution, best_fitness = self.mdmcp.solve()
        end_time = time.time()
        
        # Emit finished signal with results
        self.finished_signal.emit({
            'best_fitness': best_fitness,
            'best_solution': best_solution,
            'elapsed_time': end_time - self.start_time
        })


class MDMCPVisualization(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.tracker_data = {
            'times': [],
            'best_fitness': [],
            'population_diversity': []
            
        }
        self.mdmcp_runner = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_elapsed_time)
        self.weights = None  # Store the weight matrix
        
    def initUI(self):
        self.setWindowTitle('MDMCP Algorithm Visualization')
        self.setGeometry(100, 100, 1200, 800)
        
        # Main widget and layout
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        
        # Create tabs
        self.tabs = QTabWidget()
        
        # Tab 1: Parameters and Execution
        self.tab_execution = QWidget()
        self.setup_execution_tab()
        self.tabs.addTab(self.tab_execution, "Execution")
        
        # Tab 2: Visualization
        self.tab_visualization = QWidget()
        self.setup_visualization_tab()
        self.tabs.addTab(self.tab_visualization, "Visualization")
        
        # Tab 3: Results
        self.tab_results = QWidget()
        self.setup_results_tab()
        self.tabs.addTab(self.tab_results, "Results")
        
        main_layout.addWidget(self.tabs)
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)
        
    def setup_execution_tab(self):
        layout = QVBoxLayout()
        
        # Input parameters
        param_group = QGroupBox("Algorithm Parameters")
        param_layout = QGridLayout()
        
        # Population size
        param_layout.addWidget(QLabel("Population Size:"), 0, 0)
        self.pop_size_spin = QSpinBox()
        self.pop_size_spin.setRange(2, 100)
        self.pop_size_spin.setValue(10)
        param_layout.addWidget(self.pop_size_spin, 0, 1)
        
        # Cutoff time
        param_layout.addWidget(QLabel("Cutoff Time (s):"), 1, 0)
        self.cutoff_spin = QSpinBox()
        self.cutoff_spin.setRange(5, 3600)
        self.cutoff_spin.setValue(60)
        param_layout.addWidget(self.cutoff_spin, 1, 1)
        
        # Theta size
        param_layout.addWidget(QLabel("Theta Size:"), 2, 0)
        self.theta_size_spin = QDoubleSpinBox()
        self.theta_size_spin.setRange(0.01, 1.0)
        self.theta_size_spin.setValue(0.1)
        self.theta_size_spin.setSingleStep(0.01)
        param_layout.addWidget(self.theta_size_spin, 2, 1)
        
        # Theta cool
        param_layout.addWidget(QLabel("Theta Cool:"), 3, 0)
        self.theta_cool_spin = QDoubleSpinBox()
        self.theta_cool_spin.setRange(0.5, 0.99)
        self.theta_cool_spin.setValue(0.95)
        self.theta_cool_spin.setSingleStep(0.01)
        param_layout.addWidget(self.theta_cool_spin, 3, 1)
        
        # Theta minper
        param_layout.addWidget(QLabel("Theta MinPer:"), 4, 0)
        self.theta_minper_spin = QDoubleSpinBox()
        self.theta_minper_spin.setRange(0.001, 0.5)
        self.theta_minper_spin.setValue(0.01)
        self.theta_minper_spin.setSingleStep(0.005)
        param_layout.addWidget(self.theta_minper_spin, 4, 1)
        
        param_group.setLayout(param_layout)
        layout.addWidget(param_group)
        
        # Input data
        data_group = QGroupBox("Input Data")
        data_layout = QVBoxLayout()
        
        # Random matrix generation (second row)
        random_matrix_layout = QHBoxLayout()
        random_matrix_layout.addWidget(QLabel("Generate Matrix:"))
        
        self.matrix_size_spin = QSpinBox()
        self.matrix_size_spin.setRange(5, 1000)
        self.matrix_size_spin.setValue(20)
        random_matrix_layout.addWidget(self.matrix_size_spin)
        
        self.generate_btn = QPushButton("With Clear Cliques")
        self.generate_btn.clicked.connect(self.generate_random_matrix)
        random_matrix_layout.addWidget(self.generate_btn)
        
        self.generate_less_biased_btn = QPushButton("Less Biased")
        self.generate_less_biased_btn.clicked.connect(self.generate_less_biased_matrix)
        random_matrix_layout.addWidget(self.generate_less_biased_btn)
        
        data_layout.addLayout(random_matrix_layout)
        
        # Load matrix from file
        load_matrix_layout = QHBoxLayout()
        
        self.matrix_info_label = QLabel("No matrix loaded")
        load_matrix_layout.addWidget(self.matrix_info_label)
        
        data_layout.addLayout(load_matrix_layout)
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Execution controls
        exec_group = QGroupBox("Execution")
        exec_layout = QVBoxLayout()
        
        # Start/Stop buttons
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.start_algorithm)
        btn_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_algorithm)
        self.stop_btn.setEnabled(False)
        btn_layout.addWidget(self.stop_btn)
        
        exec_layout.addLayout(btn_layout)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        exec_layout.addWidget(self.progress_bar)
        
        # Status
        status_layout = QHBoxLayout()
        status_layout.addWidget(QLabel("Status:"))
        self.status_label = QLabel("Ready")
        status_layout.addWidget(self.status_label)
        
        status_layout.addWidget(QLabel("Elapsed Time:"))
        self.elapsed_time_label = QLabel("00:00:00")
        status_layout.addWidget(self.elapsed_time_label)
        
        status_layout.addWidget(QLabel("Best Fitness:"))
        self.best_fitness_label = QLabel("N/A")
        status_layout.addWidget(self.best_fitness_label)
        
        exec_layout.addLayout(status_layout)
        
        exec_group.setLayout(exec_layout)
        layout.addWidget(exec_group)
        
        self.tab_execution.setLayout(layout)
    def setup_visualization_tab(self):
        layout = QVBoxLayout()
        
        # Create two figures for plots
        self.fig1, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(10, 4))
        self.fig1.tight_layout(pad=3.0)
        
        # Configure the left plot - Best Fitness Over Time
        self.ax1.set_title("Best Fitness Over Time")
        self.ax1.set_xlabel("Time (s)")
        self.ax1.set_ylabel("Fitness")
        self.line1, = self.ax1.plot([], [], 'b-')
        
        
        
       
        
        
        # Add canvases to layout
        self.canvas1 = FigureCanvas(self.fig1)
        layout.addWidget(self.canvas1)
        
        
        
        # Add update interval control
        update_layout = QHBoxLayout()
        update_layout.addWidget(QLabel("Update Interval (ms):"))
        
        self.update_interval_spin = QSpinBox()
        self.update_interval_spin.setRange(100, 5000)
        self.update_interval_spin.setValue(1000)
        self.update_interval_spin.setSingleStep(100)
        update_layout.addWidget(self.update_interval_spin)
        
        layout.addLayout(update_layout)
        
        self.tab_visualization.setLayout(layout)
    
    def setup_results_tab(self):
        # Use a splitter to allow resizing between matrix and results
        splitter = QSplitter(Qt.Vertical)
        
        # Results display
        results_widget = QWidget()
        results_layout = QVBoxLayout(results_widget)
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        results_layout.addWidget(self.results_text)
        
        
        
        splitter.addWidget(results_widget)
        
        # Matrix display with scrollable area
        matrix_widget = QWidget()
        matrix_layout = QVBoxLayout(matrix_widget)
        
        matrix_label = QLabel("Original Weight Matrix:")
        matrix_layout.addWidget(matrix_label)
        
        # Create figure for matrix visualization
        self.matrix_fig, self.matrix_ax = plt.subplots(figsize=(8, 6))
        self.matrix_canvas = FigureCanvas(self.matrix_fig)
        
        # Make matrix display scrollable
        scroll_area = QScrollArea()
        scroll_area.setWidget(self.matrix_canvas)
        scroll_area.setWidgetResizable(True)
        matrix_layout.addWidget(scroll_area)
        
        # Add matrix visualization buttons
        matrix_btn_layout = QHBoxLayout()
        
        
        
        matrix_layout.addLayout(matrix_btn_layout)
        
        splitter.addWidget(matrix_widget)
        
        # Set initial sizes
        splitter.setSizes([400, 400])
        
        # Add splitter to tab
        layout = QVBoxLayout()
        layout.addWidget(splitter)
        self.tab_results.setLayout(layout)
    
    def generate_random_matrix(self):
        """Generate a random weight matrix with distinguishable cliques"""
        n = self.matrix_size_spin.value()
        
        # Initialize the weight matrix with zeros
        self.weights = np.zeros((n, n))
        
        # Determine the number of cliques (between 2-4 cliques depending on matrix size)
        num_cliques = min(max(2, n // 5), 4)
        
        # Determine the size of each clique
        clique_sizes = []
        nodes_left = n
        for i in range(num_cliques - 1):
            # Each clique gets a roughly equal portion of nodes, with some randomness
            clique_size = max(2, nodes_left // (num_cliques - i) + random.randint(-1, 1))
            clique_size = min(clique_size, nodes_left - (num_cliques - i - 1) * 2)
            clique_sizes.append(clique_size)
            nodes_left -= clique_size
        
        clique_sizes.append(nodes_left)  # Last clique gets remaining nodes
        
        # Create mapping of node indices to cliques
        node_to_clique = {}
        start_idx = 0
        for clique_id, size in enumerate(clique_sizes):
            for i in range(start_idx, start_idx + size):
                node_to_clique[i] = clique_id
            start_idx += size
        
        # Set weights based on clique membership
        for i in range(n):
            for j in range(i+1, n):
                # Nodes in same clique get high positive weights (5-10)
                if node_to_clique[i] == node_to_clique[j]:
                    weight = random.randint(5, 10)
                # Nodes in different cliques get low or negative weights (-10 to 2)
                else:
                    weight = random.randint(-10, 2)
                # Make sure the matrix is symmetric
                self.weights[i][j] = weight
                self.weights[j][i] = weight
        
        # Display clique information
        clique_info = ", ".join([f"Clique {i+1}: {size} nodes" for i, size in enumerate(clique_sizes)])
        self.matrix_info_label.setText(f"Generated {n}x{n} matrix with {num_cliques} cliques ({clique_info})")
        
        # Display the matrix
        self.display_matrix()
    def reset_tracker_data(self):
        """Reset all tracking data before a new run"""
        self.tracker_data = {
            'times': [],
            'best_fitness': [],
            'population_diversity': []
        }
        self.best_fitness_label.setText("N/A")
        self.progress_bar.setValue(0)
        self.results_text.clear()
        
        # Reset plots
        self.line1.set_data([], [])
        self.ax1.relim()
        self.ax1.autoscale_view()
        self.canvas1.draw()
        def display_matrix(self):
            """Display the weight matrix as a heatmap"""
            if self.weights is None:
                return
                
            # Clear previous plot
            self.matrix_ax.clear()
            
            # Create heatmap
            cmap = plt.cm.RdBu_r  # Red-Blue colormap (negative values are red, positive are blue)
            im = self.matrix_ax.imshow(self.weights, cmap=cmap, interpolation='nearest')
            
            # Add colorbar
            cbar = self.matrix_fig.colorbar(im, ax=self.matrix_ax)
            cbar.set_label('Weight')
            
            # Add labels
            self.matrix_ax.set_title("Weight Matrix")
            
            # If matrix is small enough, show indices
            if self.weights.shape[0] <= 50:
                # Add tick labels
                self.matrix_ax.set_xticks(np.arange(self.weights.shape[1]))
                self.matrix_ax.set_yticks(np.arange(self.weights.shape[0]))
                self.matrix_ax.set_xticklabels(np.arange(self.weights.shape[1]))
                self.matrix_ax.set_yticklabels(np.arange(self.weights.shape[0]))
                
                # Rotate x tick labels
                plt.setp(self.matrix_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
                
                # Show all ticks
                self.matrix_ax.tick_params(axis='both', which='both', length=0)
            else:
                # For large matrices, don't show individual indices to avoid overcrowding
                step = max(1, self.weights.shape[0] // 10)
                self.matrix_ax.set_xticks(np.arange(0, self.weights.shape[1], step))
                self.matrix_ax.set_yticks(np.arange(0, self.weights.shape[0], step))
                self.matrix_ax.set_xticklabels(np.arange(0, self.weights.shape[1], step))
                self.matrix_ax.set_yticklabels(np.arange(0, self.weights.shape[0], step))
            
            self.matrix_fig.tight_layout()
            self.matrix_canvas.draw()
    
    def start_algorithm(self):
        """Start the MDMCP algorithm"""
        if not hasattr(self, 'weights') or self.weights is None:
            self.status_label.setText("Error: No matrix loaded")
            return
        
        # Reset all tracking data and UI elements
        self.reset_tracker_data()
        self.start_time = time.time()
        
        # Update UI
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Running...")
        
        # Rest of the method remains the same...
        
        # Create and start the MDMCP runner thread
        self.mdmcp_runner = MDMCPRunner(
            weights=self.weights,
            population_size=self.pop_size_spin.value(),
            cutoff_time=self.cutoff_spin.value(),
            theta_size=self.theta_size_spin.value(),
            theta_cool=self.theta_cool_spin.value(),
            theta_minper=self.theta_minper_spin.value()
        )
        
        # Connect signals
        self.mdmcp_runner.update_signal.connect(self.update_tracker_data)
        self.mdmcp_runner.finished_signal.connect(self.algorithm_finished)
        
        # Start the runner and timer
        self.mdmcp_runner.start()
        self.timer.start(self.update_interval_spin.value())
    def generate_less_biased_matrix(self):
        """Generate a random weight matrix with less obvious clique structure"""
        n = self.matrix_size_spin.value()
        
        # Initialize the weight matrix with random values
        self.weights = np.random.randint(-5, 10, size=(n, n))
        
        # Make the matrix symmetric
        for i in range(n):
            for j in range(i+1, n):
                self.weights[j][i] = self.weights[i][j]
        
        # Set diagonal to 0
        np.fill_diagonal(self.weights, 0)
        
        self.matrix_info_label.setText(f"Generated less biased {n}x{n} matrix")
        self.display_matrix()
    def stop_algorithm(self):
        """Stop the running algorithm"""
        if self.mdmcp_runner and self.mdmcp_runner.isRunning():
            self.mdmcp_runner.terminate()
            self.timer.stop()
            self.status_label.setText("Stopped")
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
    
    def update_elapsed_time(self):
        """Update the elapsed time label"""
        if hasattr(self, 'start_time'):
            elapsed = time.time() - self.start_time
            hours, remainder = divmod(int(elapsed), 3600)
            minutes, seconds = divmod(remainder, 60)
            self.elapsed_time_label.setText(f"{hours:02}:{minutes:02}:{seconds:02}")
            
            # Update progress bar
            if hasattr(self, 'mdmcp_runner') and self.mdmcp_runner:
                cutoff_time = self.cutoff_spin.value()
                progress = min(int((elapsed / cutoff_time) * 100), 100)
                self.progress_bar.setValue(progress)
            
            # Update plots
            self.update_plots()
    
    def update_tracker_data(self, data):
        """Update tracker data with new information from the algorithm"""
        current_time = data['elapsed_time']
        
        # Update best fitness
        self.tracker_data['times'].append(current_time)
        self.tracker_data['best_fitness'].append(data['best_fitness'])
        self.best_fitness_label.setText(f"{data['best_fitness']:.2f}")
        
        # Calculate population diversity (average distance between solutions)
        population = data['population']
        if len(population) > 1:
            total_distance = 0
            comparisons = 0
            for i in range(len(population)):
                for j in range(i+1, len(population)):
                    if hasattr(self.mdmcp_runner.mdmcp, 'calculate_distance'):
                        dist = self.mdmcp_runner.mdmcp.calculate_distance(population[i][0], population[j][0])
                        total_distance += dist
                        comparisons += 1
            
            if comparisons > 0:
                avg_distance = total_distance / comparisons
                self.tracker_data['population_diversity'].append(avg_distance)
            else:
                self.tracker_data['population_diversity'].append(0)
        else:
            self.tracker_data['population_diversity'].append(0)
        
        
    def update_plots(self):
        """Update the visualization plots"""
        if not self.tracker_data['times']:
            return
        
        # Update best fitness plot
        self.line1.set_data(self.tracker_data['times'], self.tracker_data['best_fitness'])
        self.ax1.relim()
        self.ax1.autoscale_view()
        
       
        
        # Update population fitness distribution
       
        
        # Redraw canvases
        self.canvas1.draw()
       
    
    def algorithm_finished(self, data):
        """Handle algorithm completion"""
        self.timer.stop()
        
        # Update UI
        self.status_label.setText("Completed")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        
        # Update best fitness
        self.best_fitness_label.setText(f"{data['best_fitness']:.2f}")
        
        # Update results tab
        result_text = f"Algorithm finished in {data['elapsed_time']:.2f} seconds\n\n"
        result_text += f"Best Fitness: {data['best_fitness']:.2f}\n\n"
        result_text += "Best Solution:\n"
        
        for i, subset in enumerate(data['best_solution']):
            result_text += f"Subset {i+1}: {subset}\n"
        
        self.results_text.setText(result_text)
        
        # Make sure matrix is displayed
    
        
        # Switch to results tab
        self.tabs.setCurrentIndex(2)
    def display_matrix(self):
        """Display the weight matrix as a heatmap"""
        if self.weights is None:
            return
                
        # Clear previous plot
        self.matrix_ax.clear()
        
        # Create heatmap
        cmap = plt.cm.RdBu_r  # Red-Blue colormap (negative values are red, positive are blue)
        im = self.matrix_ax.imshow(self.weights, cmap=cmap, interpolation='nearest')
        
        # Add colorbar
        cbar = self.matrix_fig.colorbar(im, ax=self.matrix_ax)
        cbar.set_label('Weight')
        
        # Add labels
        self.matrix_ax.set_title("Weight Matrix")
        
        # If matrix is small enough, show indices
        if self.weights.shape[0] <= 50:
            # Add tick labels
            self.matrix_ax.set_xticks(np.arange(self.weights.shape[1]))
            self.matrix_ax.set_yticks(np.arange(self.weights.shape[0]))
            self.matrix_ax.set_xticklabels(np.arange(self.weights.shape[1]))
            self.matrix_ax.set_yticklabels(np.arange(self.weights.shape[0]))
            
            # Rotate x tick labels
            plt.setp(self.matrix_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
            
            # Show all ticks
            self.matrix_ax.tick_params(axis='both', which='both', length=0)
        else:
            # For large matrices, don't show individual indices to avoid overcrowding
            step = max(1, self.weights.shape[0] // 10)
            self.matrix_ax.set_xticks(np.arange(0, self.weights.shape[1], step))
            self.matrix_ax.set_yticks(np.arange(0, self.weights.shape[0], step))
            self.matrix_ax.set_xticklabels(np.arange(0, self.weights.shape[1], step))
            self.matrix_ax.set_yticklabels(np.arange(0, self.weights.shape[0], step))
        
        # Add grid to make it easier to read
        self.matrix_ax.grid(False)
        
        # Ensure proper layout and draw the plot
        self.matrix_fig.tight_layout()
        self.matrix_canvas.draw()
    def display_solution_matrix(self, solution):
        """Display the solution with cliques highlighted"""
        if self.weights is None or not solution:
            return
                
        # Create a reordered matrix based on the solution
        n = len(self.weights)
        
        # Create mapping from original indices to new indices
        new_to_old = []
        for subset in solution:
            new_to_old.extend(subset)
        
        # Create the reordered matrix
        reordered = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i < len(new_to_old) and j < len(new_to_old):
                    reordered[i, j] = self.weights[new_to_old[i], new_to_old[j]]
        
        # Clear previous plot
        self.matrix_ax.clear()
        
        # Create heatmap
        cmap = plt.cm.RdBu_r
        im = self.matrix_ax.imshow(reordered, cmap=cmap, interpolation='nearest')
        
        # Add colorbar
        cbar = self.matrix_fig.colorbar(im, ax=self.matrix_ax)
        cbar.set_label('Weight')
        
        # Add lines to separate cliques
        current_idx = 0
        for subset in solution:
            current_idx += len(subset)
            if current_idx < n:
                self.matrix_ax.axhline(y=current_idx - 0.5, color='black', linestyle='-', linewidth=2)
                self.matrix_ax.axvline(x=current_idx - 0.5, color='black', linestyle='-', linewidth=2)
        
        # Add title
        self.matrix_ax.set_title("Reordered Matrix by Solution Cliques")
        
        # Adjust labels if needed
        if n <= 50:
            # Create new labels based on the reordering
            new_labels = []
            for idx in new_to_old:
                new_labels.append(str(idx))
            
            self.matrix_ax.set_xticks(np.arange(len(new_labels)))
            self.matrix_ax.set_yticks(np.arange(len(new_labels)))
            self.matrix_ax.set_xticklabels(new_labels)
            self.matrix_ax.set_yticklabels(new_labels)
            
            # Rotate x tick labels
            plt.setp(self.matrix_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        else:
            step = max(1, n // 10)
            self.matrix_ax.set_xticks(np.arange(0, n, step))
            self.matrix_ax.set_yticks(np.arange(0, n, step))
        
        self.matrix_fig.tight_layout()
        self.matrix_canvas.draw()
    def algorithm_finished(self, data):
        """Handle algorithm completion"""
        self.timer.stop()
        
        # Update UI
        self.status_label.setText("Completed")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        
        # Update best fitness
        self.best_fitness_label.setText(f"{data['best_fitness']:.2f}")
        
        # Update results tab
        result_text = f"Algorithm finished in {data['elapsed_time']:.2f} seconds\n\n"
        result_text += f"Best Fitness: {data['best_fitness']:.2f}\n\n"
        result_text += "Best Solution:\n"
        
        for i, subset in enumerate(data['best_solution']):
            result_text += f"Subset {i+1}: {subset}\n"
        
        self.results_text.setText(result_text)
        
        # Display original matrix and reordered solution matrix
        self.display_matrix()
        self.display_solution_matrix(data['best_solution'])
        
        # Switch to results tab
        self.tabs.setCurrentIndex(2)
 
    

def main():
    app = QApplication(sys.argv)
    window = MDMCPVisualization()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()