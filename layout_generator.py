"""
Building Layout Generator - Python Version

Uses evolutionary search algorithm to generate optimal building layouts
on a 200m × 140m site with rule-dominant fitness scoring.

Rule Implementation Mapping:
- Rule 1: check_fully_inside()     - Buildings fully inside site
- Rule 2: check_building_distance() - Building distance ≥ 15m (edge-to-edge)
- Rule 3: check_boundary_distance() - Boundary distance ≥ 10m (edge-to-edge)
- Rule 4: check_neighbor_mix()      - Each Tower A needs Tower B within 60m (edge-to-edge)
- Rule 5: check_no_plaza_overlap()  - No overlap with central plaza

Usage:
    python layout_generator.py

Output:
    - Displays matplotlib figure with multiple layouts
    - Saves layouts to 'layouts_output.png'
"""

import random
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ===== CONFIGURATION =====

@dataclass
class Config:
    # Site dimensions
    SITE_WIDTH: float = 200.0
    SITE_HEIGHT: float = 140.0
    
    # Building types
    TOWER_A_WIDTH: float = 30.0
    TOWER_A_HEIGHT: float = 20.0
    TOWER_B_WIDTH: float = 20.0
    TOWER_B_HEIGHT: float = 20.0
    
    # Central plaza - Fixed at center: (200-40)/2 = 80, (140-40)/2 = 50
    PLAZA_WIDTH: float = 40.0
    PLAZA_HEIGHT: float = 40.0
    PLAZA_X: float = 80.0  # Deterministic center position
    PLAZA_Y: float = 50.0  # Deterministic center position
    
    # Rule thresholds (all distances are edge-to-edge)
    MIN_BUILDING_DISTANCE: float = 15.0  # Rule 2
    MIN_BOUNDARY_DISTANCE: float = 10.0  # Rule 3
    NEIGHBOR_MIX_DISTANCE: float = 60.0  # Rule 4
    
    # Fitness scoring (rule-dominant)
    VIOLATION_PENALTY: float = -1000.0   # Heavy penalty per rule violation
    BUILDING_BONUS: float = 10.0         # Bonus per building placed
    AREA_BONUS_MULTIPLIER: float = 0.01  # Bonus multiplier for total area
    
    # Diversity enforcement
    DIVERSITY_THRESHOLD: float = 20.0    # Minimum centroid distance for diversity
    
    # Mutation probabilities (tunable)
    MUTATION_ADD: float = 0.30           # Probability to add a building
    MUTATION_REMOVE: float = 0.20        # Probability to remove a building
    MUTATION_MOVE: float = 0.50          # Probability to move a building
    
    # Algorithm parameters
    POPULATION_SIZE: int = 50
    GENERATIONS: int = 100
    MUTATION_RATE: float = 0.3
    LAYOUTS_TO_GENERATE: int = 4


CONFIG = Config()


# ===== BUILDING CLASS =====

@dataclass
class Building:
    """Represents a tower with position and dimensions."""
    x: float  # Bottom-left corner X
    y: float  # Bottom-left corner Y
    building_type: str  # 'A' or 'B'
    
    @property
    def width(self) -> float:
        return CONFIG.TOWER_A_WIDTH if self.building_type == 'A' else CONFIG.TOWER_B_WIDTH
    
    @property
    def height(self) -> float:
        return CONFIG.TOWER_A_HEIGHT if self.building_type == 'A' else CONFIG.TOWER_B_HEIGHT
    
    @property
    def bounds(self) -> Dict[str, float]:
        """Get building bounds."""
        return {
            'left': self.x,
            'right': self.x + self.width,
            'bottom': self.y,
            'top': self.y + self.height
        }
    
    @property
    def center(self) -> Tuple[float, float]:
        """Get center point."""
        return (self.x + self.width / 2, self.y + self.height / 2)
    
    @property
    def area(self) -> float:
        """Get area."""
        return self.width * self.height
    
    def clone(self) -> 'Building':
        """Clone building."""
        return Building(self.x, self.y, self.building_type)


# ===== GEOMETRY UTILITIES =====

class Geometry:
    """Geometry utility functions."""
    
    @staticmethod
    def rectangles_overlap(rect1: Dict, rect2: Dict) -> bool:
        """Check if two rectangles overlap."""
        return not (
            rect1['right'] <= rect2['left'] or
            rect1['left'] >= rect2['right'] or
            rect1['top'] <= rect2['bottom'] or
            rect1['bottom'] >= rect2['top']
        )
    
    @staticmethod
    def edge_to_edge_distance(rect1: Dict, rect2: Dict) -> float:
        """
        Calculate minimum edge-to-edge distance between two rectangles.
        Returns 0 if rectangles overlap.
        """
        # Check for overlap first
        if Geometry.rectangles_overlap(rect1, rect2):
            return 0.0
        
        # Calculate horizontal and vertical gaps
        dx = 0.0
        dy = 0.0
        
        # Horizontal distance
        if rect1['right'] < rect2['left']:
            dx = rect2['left'] - rect1['right']
        elif rect2['right'] < rect1['left']:
            dx = rect1['left'] - rect2['right']
        
        # Vertical distance
        if rect1['top'] < rect2['bottom']:
            dy = rect2['bottom'] - rect1['top']
        elif rect2['top'] < rect1['bottom']:
            dy = rect1['bottom'] - rect2['top']
        
        # If aligned on one axis, return the gap on the other
        if dx == 0:
            return dy
        if dy == 0:
            return dx
        
        # Corner-to-corner distance
        return math.sqrt(dx * dx + dy * dy)
    
    @staticmethod
    def is_inside_site(building: Building) -> bool:
        """Check if a building is fully inside the site (Rule 1)."""
        bounds = building.bounds
        return (bounds['left'] >= 0 and
                bounds['right'] <= CONFIG.SITE_WIDTH and
                bounds['bottom'] >= 0 and
                bounds['top'] <= CONFIG.SITE_HEIGHT)
    
    @staticmethod
    def overlaps_plaza(building: Building) -> bool:
        """Check if a building overlaps with the plaza (Rule 5)."""
        building_bounds = building.bounds
        plaza_bounds = {
            'left': CONFIG.PLAZA_X,
            'right': CONFIG.PLAZA_X + CONFIG.PLAZA_WIDTH,
            'bottom': CONFIG.PLAZA_Y,
            'top': CONFIG.PLAZA_Y + CONFIG.PLAZA_HEIGHT
        }
        return Geometry.rectangles_overlap(building_bounds, plaza_bounds)
    
    @staticmethod
    def distance_to_boundary(building: Building) -> float:
        """Calculate distance from building to nearest site boundary (Rule 3)."""
        bounds = building.bounds
        return min(
            bounds['left'],                           # Distance to left edge
            CONFIG.SITE_WIDTH - bounds['right'],      # Distance to right edge
            bounds['bottom'],                         # Distance to bottom edge
            CONFIG.SITE_HEIGHT - bounds['top']        # Distance to top edge
        )


# ===== LAYOUT CLASS =====

@dataclass
class Violation:
    """Represents a rule violation."""
    rule: int
    message: str
    details: Dict = field(default_factory=dict)


class Layout:
    """Collection of buildings with validation methods."""
    
    def __init__(self, buildings: List[Building] = None):
        self.buildings: List[Building] = buildings if buildings else []
        self._violations: Optional[Dict] = None
        self._fitness: Optional[float] = None
    
    def add_building(self, building: Building):
        """Add a building."""
        self.buildings.append(building)
        self._invalidate_cache()
    
    def remove_building(self, index: int):
        """Remove a building by index."""
        self.buildings.pop(index)
        self._invalidate_cache()
    
    def _invalidate_cache(self):
        """Invalidate cached calculations."""
        self._violations = None
        self._fitness = None
    
    def get_buildings_by_type(self, building_type: str) -> List[Building]:
        """Get buildings by type."""
        return [b for b in self.buildings if b.building_type == building_type]
    
    @property
    def tower_a_count(self) -> int:
        return len(self.get_buildings_by_type('A'))
    
    @property
    def tower_b_count(self) -> int:
        return len(self.get_buildings_by_type('B'))
    
    @property
    def total_area(self) -> float:
        """Get total built area."""
        return sum(b.area for b in self.buildings)
    
    @property
    def average_centroid(self) -> Tuple[float, float]:
        """Calculate average centroid (for diversity)."""
        if not self.buildings:
            return (CONFIG.SITE_WIDTH / 2, CONFIG.SITE_HEIGHT / 2)
        centers = [b.center for b in self.buildings]
        avg_x = sum(c[0] for c in centers) / len(centers)
        avg_y = sum(c[1] for c in centers) / len(centers)
        return (avg_x, avg_y)
    
    # ===== RULE VALIDATORS =====
    
    def check_fully_inside(self) -> List[Violation]:
        """Rule 1: All buildings must be fully inside the site."""
        violations = []
        for i, building in enumerate(self.buildings):
            if not Geometry.is_inside_site(building):
                violations.append(Violation(
                    rule=1,
                    message=f"Building {i} outside site",
                    details={'building_index': i}
                ))
        return violations
    
    def check_building_distance(self) -> List[Violation]:
        """Rule 2: Distance between any two buildings ≥ 15m (edge-to-edge)."""
        violations = []
        for i in range(len(self.buildings)):
            for j in range(i + 1, len(self.buildings)):
                dist = Geometry.edge_to_edge_distance(
                    self.buildings[i].bounds,
                    self.buildings[j].bounds
                )
                if dist < CONFIG.MIN_BUILDING_DISTANCE:
                    violations.append(Violation(
                        rule=2,
                        message=f"Buildings {i} and {j} too close: {dist:.1f}m",
                        details={'buildings': (i, j), 'distance': dist}
                    ))
        return violations
    
    def check_boundary_distance(self) -> List[Violation]:
        """Rule 3: Distance from any building to site boundary ≥ 10m (edge-to-edge)."""
        violations = []
        for i, building in enumerate(self.buildings):
            dist = Geometry.distance_to_boundary(building)
            if dist < CONFIG.MIN_BOUNDARY_DISTANCE:
                violations.append(Violation(
                    rule=3,
                    message=f"Building {i} too close to boundary: {dist:.1f}m",
                    details={'building_index': i, 'distance': dist}
                ))
        return violations
    
    def check_neighbor_mix(self) -> List[Violation]:
        """
        Rule 4: Every Tower A must have at least one Tower B within 60m (edge-to-edge).
        Note: If neighbor-mix cannot be satisfied (no Tower B exists), layout receives hard penalty.
        """
        violations = []
        tower_as = self.get_buildings_by_type('A')
        tower_bs = self.get_buildings_by_type('B')
        
        for tower_a in tower_as:
            has_neighbor_b = False
            
            for tower_b in tower_bs:
                dist = Geometry.edge_to_edge_distance(tower_a.bounds, tower_b.bounds)
                if dist <= CONFIG.NEIGHBOR_MIX_DISTANCE:
                    has_neighbor_b = True
                    break
            
            if not has_neighbor_b:
                idx = self.buildings.index(tower_a)
                violations.append(Violation(
                    rule=4,
                    message=f"Tower A at index {idx} has no Tower B within {CONFIG.NEIGHBOR_MIX_DISTANCE}m",
                    details={'building_index': idx}
                ))
        return violations
    
    def check_no_plaza_overlap(self) -> List[Violation]:
        """Rule 5: No building footprints may overlap the central plaza."""
        violations = []
        for i, building in enumerate(self.buildings):
            if Geometry.overlaps_plaza(building):
                violations.append(Violation(
                    rule=5,
                    message=f"Building {i} overlaps central plaza",
                    details={'building_index': i}
                ))
        return violations
    
    def get_all_violations(self) -> Dict[str, List[Violation]]:
        """Run all rule checks and return violations."""
        if self._violations is not None:
            return self._violations
        
        self._violations = {
            'rule1': self.check_fully_inside(),
            'rule2': self.check_building_distance(),
            'rule3': self.check_boundary_distance(),
            'rule4': self.check_neighbor_mix(),
            'rule5': self.check_no_plaza_overlap()
        }
        return self._violations
    
    def get_violation_counts(self) -> Dict[str, int]:
        """Get violation count per rule."""
        v = self.get_all_violations()
        counts = {
            'rule1': len(v['rule1']),
            'rule2': len(v['rule2']),
            'rule3': len(v['rule3']),
            'rule4': len(v['rule4']),
            'rule5': len(v['rule5']),
        }
        counts['total'] = sum(counts.values())
        return counts
    
    def is_valid(self) -> bool:
        """Check if all rules are satisfied."""
        return self.get_violation_counts()['total'] == 0
    
    def calculate_fitness(self) -> float:
        """
        Calculate fitness score (rule-dominant).
        Rules dominate - invalid layouts are heavily penalized.
        """
        if self._fitness is not None:
            return self._fitness
        
        violations = self.get_violation_counts()
        
        # Start with penalties for violations (rule-dominant)
        fitness = violations['total'] * CONFIG.VIOLATION_PENALTY
        
        # Add bonuses only after considering violations
        fitness += len(self.buildings) * CONFIG.BUILDING_BONUS
        fitness += self.total_area * CONFIG.AREA_BONUS_MULTIPLIER
        
        self._fitness = fitness
        return fitness
    
    def clone(self) -> 'Layout':
        """Clone the layout."""
        return Layout([b.clone() for b in self.buildings])


# ===== LAYOUT GENERATOR (Evolutionary Algorithm) =====

class LayoutGenerator:
    """Evolutionary algorithm for generating building layouts."""
    
    def __init__(self, 
                 population_size: int = CONFIG.POPULATION_SIZE,
                 generations: int = CONFIG.GENERATIONS,
                 mutation_rate: float = CONFIG.MUTATION_RATE,
                 layouts_to_return: int = CONFIG.LAYOUTS_TO_GENERATE):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.layouts_to_return = layouts_to_return
    
    def random_position(self, building_type: str) -> Tuple[float, float]:
        """Generate a random building position within valid bounds."""
        width = CONFIG.TOWER_A_WIDTH if building_type == 'A' else CONFIG.TOWER_B_WIDTH
        height = CONFIG.TOWER_A_HEIGHT if building_type == 'A' else CONFIG.TOWER_B_HEIGHT
        max_x = CONFIG.SITE_WIDTH - width
        max_y = CONFIG.SITE_HEIGHT - height
        return (random.random() * max_x, random.random() * max_y)
    
    def generate_random_layout(self) -> Layout:
        """
        Generate a random layout.
        Note: Initial placements may be partially invalid but are scored with penalties.
        """
        layout = Layout()
        
        # Random number of buildings (3-10)
        num_buildings = random.randint(3, 10)
        
        for _ in range(num_buildings):
            # Roughly equal distribution, slight preference for B for neighbor-mix
            building_type = 'A' if random.random() < 0.45 else 'B'
            x, y = self.random_position(building_type)
            layout.add_building(Building(x, y, building_type))
        
        return layout
    
    def initialize_population(self) -> List[Layout]:
        """Initialize population with random layouts."""
        return [self.generate_random_layout() for _ in range(self.population_size)]
    
    def tournament_select(self, population: List[Layout], tournament_size: int = 3) -> Layout:
        """Select parent using tournament selection."""
        tournament = random.sample(population, min(tournament_size, len(population)))
        tournament.sort(key=lambda l: l.calculate_fitness(), reverse=True)
        return tournament[0]
    
    def crossover(self, parent1: Layout, parent2: Layout) -> Layout:
        """Crossover two layouts."""
        child = Layout()
        
        # Take buildings from both parents
        all_buildings = parent1.buildings + parent2.buildings
        
        # Randomly select subset
        num_to_take = random.randint(1, max(1, len(all_buildings) // 2))
        random.shuffle(all_buildings)
        
        for i in range(min(num_to_take, len(all_buildings))):
            child.add_building(all_buildings[i].clone())
        
        return child
    
    def mutate(self, layout: Layout) -> Layout:
        """
        Mutate a layout.
        Probabilities are tunable via CONFIG.
        """
        if random.random() > self.mutation_rate:
            return layout
        
        mutated = layout.clone()
        rand = random.random()
        
        if rand < CONFIG.MUTATION_ADD:
            # Add a building
            building_type = 'A' if random.random() < 0.5 else 'B'
            x, y = self.random_position(building_type)
            mutated.add_building(Building(x, y, building_type))
        elif rand < CONFIG.MUTATION_ADD + CONFIG.MUTATION_REMOVE:
            # Remove a building
            if len(mutated.buildings) > 1:
                idx = random.randint(0, len(mutated.buildings) - 1)
                mutated.remove_building(idx)
        else:
            # Move a building
            if mutated.buildings:
                idx = random.randint(0, len(mutated.buildings) - 1)
                building = mutated.buildings[idx]
                x, y = self.random_position(building.building_type)
                building.x = x
                building.y = y
                mutated._invalidate_cache()
        
        return mutated
    
    def centroid_distance(self, layout1: Layout, layout2: Layout) -> float:
        """Calculate centroid distance between two layouts (for diversity)."""
        c1 = layout1.average_centroid
        c2 = layout2.average_centroid
        return math.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
    
    def is_diverse(self, layout: Layout, existing_layouts: List[Layout]) -> bool:
        """Check if layout is diverse enough from existing set."""
        for existing in existing_layouts:
            if self.centroid_distance(layout, existing) < CONFIG.DIVERSITY_THRESHOLD:
                return False
        return True
    
    def enforce_diversity(self, population: List[Layout]) -> List[Layout]:
        """Remove near-duplicate layouts from population."""
        diverse = []
        sorted_pop = sorted(population, key=lambda l: l.calculate_fitness(), reverse=True)
        
        for layout in sorted_pop:
            if self.is_diverse(layout, diverse):
                diverse.append(layout)
        
        return diverse
    
    def generate(self, verbose: bool = True) -> List[Layout]:
        """Run the evolutionary algorithm."""
        population = self.initialize_population()
        
        for gen in range(self.generations):
            if verbose and gen % 20 == 0:
                best_fitness = max(l.calculate_fitness() for l in population)
                print(f"Generation {gen + 1}/{self.generations} - Best fitness: {best_fitness:.1f}")
            
            # Evaluate and sort
            population.sort(key=lambda l: l.calculate_fitness(), reverse=True)
            
            # Enforce diversity periodically
            if gen % 10 == 0:
                population = self.enforce_diversity(population)
            
            # Ensure population size
            while len(population) < self.population_size:
                population.append(self.generate_random_layout())
            
            # Select top half
            survivors = population[:self.population_size // 2]
            
            # Create offspring
            offspring = []
            while len(survivors) + len(offspring) < self.population_size:
                parent1 = self.tournament_select(survivors)
                parent2 = self.tournament_select(survivors)
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                offspring.append(child)
            
            population = survivors + offspring
        
        # Final sort and diversity enforcement
        population.sort(key=lambda l: l.calculate_fitness(), reverse=True)
        diverse_results = self.enforce_diversity(population)
        
        if verbose:
            print(f"Generation {self.generations}/{self.generations} - Complete!")
        
        return diverse_results[:self.layouts_to_return]


# ===== VISUALIZATION =====

class LayoutVisualizer:
    """Matplotlib-based layout visualization."""
    
    # Colors
    TOWER_A_COLOR = '#4a90d9'
    TOWER_B_COLOR = '#5cb85c'
    PLAZA_COLOR = '#f0ad4e'
    VIOLATION_COLOR = '#d9534f'
    SITE_COLOR = '#2a2a4a'
    BACKGROUND_COLOR = '#1a1a2e'
    
    def __init__(self, layouts: List[Layout]):
        self.layouts = layouts
    
    def plot(self, save_path: str = None, show: bool = True):
        """Plot all layouts in a grid."""
        n = len(self.layouts)
        cols = 2
        rows = (n + 1) // 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(14, 7 * rows))
        fig.patch.set_facecolor(self.BACKGROUND_COLOR)
        
        if n == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [axes]
        
        for idx, layout in enumerate(self.layouts):
            row = idx // cols
            col = idx % cols
            ax = axes[row][col] if rows > 1 else axes[col]
            self._plot_layout(ax, layout, idx + 1)
        
        # Hide unused subplots
        for idx in range(n, rows * cols):
            row = idx // cols
            col = idx % cols
            ax = axes[row][col] if rows > 1 else axes[col]
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, facecolor=self.BACKGROUND_COLOR, 
                       edgecolor='none', bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        if show:
            plt.show()
        
        return fig
    
    def _plot_layout(self, ax, layout: Layout, number: int):
        """Plot a single layout."""
        ax.set_facecolor(self.SITE_COLOR)
        
        # Set limits with padding
        padding = 5
        ax.set_xlim(-padding, CONFIG.SITE_WIDTH + padding)
        ax.set_ylim(-padding, CONFIG.SITE_HEIGHT + padding)
        ax.set_aspect('equal')
        
        # Draw site boundary
        site_rect = patches.Rectangle(
            (0, 0), CONFIG.SITE_WIDTH, CONFIG.SITE_HEIGHT,
            linewidth=2, edgecolor='white', facecolor='none',
            linestyle='--', alpha=0.6
        )
        ax.add_patch(site_rect)
        
        # Draw plaza
        plaza_rect = patches.Rectangle(
            (CONFIG.PLAZA_X, CONFIG.PLAZA_Y), CONFIG.PLAZA_WIDTH, CONFIG.PLAZA_HEIGHT,
            linewidth=2, edgecolor=self.PLAZA_COLOR, facecolor=self.PLAZA_COLOR,
            alpha=0.3
        )
        ax.add_patch(plaza_rect)
        ax.text(
            CONFIG.PLAZA_X + CONFIG.PLAZA_WIDTH / 2,
            CONFIG.PLAZA_Y + CONFIG.PLAZA_HEIGHT / 2,
            'PLAZA', ha='center', va='center', fontsize=10,
            color=self.PLAZA_COLOR, fontweight='bold'
        )
        
        # Get violations
        violations = layout.get_all_violations()
        violating_buildings = set()
        
        # Collect violating building indices
        for v in violations['rule1']:
            violating_buildings.add(v.details['building_index'])
        for v in violations['rule3']:
            violating_buildings.add(v.details['building_index'])
        for v in violations['rule4']:
            violating_buildings.add(v.details['building_index'])
        for v in violations['rule5']:
            violating_buildings.add(v.details['building_index'])
        
        # Draw Rule 2 violation lines
        for v in violations['rule2']:
            i, j = v.details['buildings']
            violating_buildings.add(i)
            violating_buildings.add(j)
            b1, b2 = layout.buildings[i], layout.buildings[j]
            c1, c2 = b1.center, b2.center
            ax.plot([c1[0], c2[0]], [c1[1], c2[1]], 
                   color=self.VIOLATION_COLOR, linestyle='--', linewidth=1.5, alpha=0.8)
            mid_x, mid_y = (c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2
            ax.text(mid_x, mid_y + 3, f"{v.details['distance']:.1f}m", 
                   ha='center', fontsize=8, color=self.VIOLATION_COLOR)
        
        # Draw buildings
        for i, building in enumerate(layout.buildings):
            has_violation = i in violating_buildings
            color = self.VIOLATION_COLOR if has_violation else (
                self.TOWER_A_COLOR if building.building_type == 'A' else self.TOWER_B_COLOR
            )
            
            rect = patches.Rectangle(
                (building.x, building.y), building.width, building.height,
                linewidth=2, edgecolor=color, facecolor=color, alpha=0.7
            )
            ax.add_patch(rect)
            
            # Label
            cx, cy = building.center
            ax.text(cx, cy, building.building_type, ha='center', va='center',
                   fontsize=12, color='white', fontweight='bold')
        
        # Draw scale
        scale_y = -3
        ax.plot([5, 25], [scale_y, scale_y], color='white', linewidth=2, alpha=0.6)
        ax.plot([5, 5], [scale_y - 1, scale_y + 1], color='white', linewidth=2, alpha=0.6)
        ax.plot([25, 25], [scale_y - 1, scale_y + 1], color='white', linewidth=2, alpha=0.6)
        ax.text(15, scale_y - 3, '20m', ha='center', fontsize=8, color='white', alpha=0.6)
        
        # Title and stats
        violation_counts = layout.get_violation_counts()
        is_valid = violation_counts['total'] == 0
        
        status = "✓ All Rules Satisfied" if is_valid else f"✗ {violation_counts['total']} Violation(s)"
        status_color = '#22c55e' if is_valid else self.VIOLATION_COLOR
        
        ax.set_title(
            f"Layout #{number}\n"
            f"Tower A: {layout.tower_a_count} | Tower B: {layout.tower_b_count} | "
            f"Area: {layout.total_area:,.0f} m²\n"
            f"{status}",
            fontsize=11, color='white', pad=10
        )
        
        # Rule status bar at bottom
        rule_status = []
        for r in range(1, 6):
            count = violation_counts[f'rule{r}']
            symbol = '✓' if count == 0 else f'✗({count})'
            rule_status.append(f"R{r}:{symbol}")
        
        ax.text(
            CONFIG.SITE_WIDTH / 2, CONFIG.SITE_HEIGHT + 3,
            '  '.join(rule_status),
            ha='center', fontsize=9, color='#a0a0b0'
        )
        
        ax.axis('off')


# ===== MAIN =====

def main():
    """Main function to run the layout generator."""
    print("=" * 60)
    print("Building Layout Generator - Python Version")
    print("=" * 60)
    print(f"\nSite: {CONFIG.SITE_WIDTH}m × {CONFIG.SITE_HEIGHT}m")
    print(f"Plaza: {CONFIG.PLAZA_WIDTH}m × {CONFIG.PLAZA_HEIGHT}m at ({CONFIG.PLAZA_X}, {CONFIG.PLAZA_Y})")
    print(f"Tower A: {CONFIG.TOWER_A_WIDTH}m × {CONFIG.TOWER_A_HEIGHT}m")
    print(f"Tower B: {CONFIG.TOWER_B_WIDTH}m × {CONFIG.TOWER_B_HEIGHT}m")
    print(f"\nGenerating {CONFIG.LAYOUTS_TO_GENERATE} layouts...")
    print(f"Population: {CONFIG.POPULATION_SIZE}, Generations: {CONFIG.GENERATIONS}")
    print("-" * 60)
    
    # Generate layouts
    generator = LayoutGenerator()
    layouts = generator.generate()
    
    # Print statistics
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    for i, layout in enumerate(layouts):
        violations = layout.get_violation_counts()
        is_valid = violations['total'] == 0
        
        print(f"\nLayout #{i + 1}:")
        print(f"  Tower A: {layout.tower_a_count}")
        print(f"  Tower B: {layout.tower_b_count}")
        print(f"  Total Area: {layout.total_area:,.0f} m²")
        print(f"  Fitness: {layout.calculate_fitness():.1f}")
        print(f"  Valid: {'Yes ✓' if is_valid else 'No ✗'}")
        
        if not is_valid:
            print(f"  Violations:")
            for r in range(1, 6):
                if violations[f'rule{r}'] > 0:
                    print(f"    Rule {r}: {violations[f'rule{r}']} violation(s)")
    
    # Visualize
    print("\n" + "-" * 60)
    print("Generating visualization...")
    
    visualizer = LayoutVisualizer(layouts)
    visualizer.plot(save_path='layouts_output.png', show=True)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
