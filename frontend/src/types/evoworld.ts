export type EcologicalRole = "herbivore" | "omnivore" | "carnivore";
export type HeatmapMode = "off" | "food" | "density" | "deaths" | "temperature" | "echo";

export interface TerrainSummary {
  rows: number;
  cols: number;
  tile_size: number;
  terrain: number[][];
  temperature_grid?: number[][];
  ambient_temperature: number;
  daylight: number;
  season_phase: number;
  food_multiplier: number;
  crowding_factor?: number;
}

export interface HeatmapData {
  rows: number;
  cols: number;
  tile_size: number;
  density: number[][];
  food: number[][];
  deaths: number[][];
  temperature: number[][];
  echo?: number[][];
}

export interface EchoSummary {
  enabled: boolean;
  mean_intensity: number;
  max_intensity: number;
  total_intensity: number;
  nonzero_tiles: number;
  total_tiles: number;
  spatial_concentration: number;
}

export type StellarEraKey = "awakening" | "eclipse" | "collapse" | "rebirth" | "disabled";

export interface StellarEraRecord {
  tick: number;
  time: number;
  segment_index: number;
  cycle_number: number;
  from_era: string | null;
  to_era: StellarEraKey;
  label: string;
  kind: "era_start" | "era_transition";
}

export interface StellarSummary {
  enabled: boolean;
  current_era: StellarEraKey;
  era_label: string;
  era_index: number;
  cycle_number: number;
  elapsed_in_era: number;
  era_duration: number;
  era_progress: number;
  next_era: StellarEraKey | null;
  next_era_label: string | null;
  ticks_until_transition: number | null;
  stellar_irradiance: number;
  stellar_temp_offset: number;
  stellar_productivity: number;
  effective_illumination: number;
  ambient_temperature: number;
  repeat_sequence: boolean;
  era_history?: StellarEraRecord[];
}

export interface SignalPulseRender {
  id: number;
  eid: number;
  x: number;
  y: number;
  r: number;
  i: number;
  age_frac: number;
}

export interface CommunicationSummary {
  enabled: boolean;
  reception_enabled: boolean;
  active_signals_count: number;
  last_tick_emitted: number;
  last_tick_mean_intensity: number;
  last_tick_emission_energy: number;
  last_tick_receptions: number;
  mean_active_intensity: number;
  total_signals_emitted: number;
  total_signal_receptions: number;
  total_emission_energy_spent: number;
  total_suppressed_emissions: number;
  signals?: SignalPulseRender[];
}

export interface CommunicationDetails {
  enabled: boolean;
  supported: boolean;
  reception_enabled: boolean;
  genotype: {
    emission_gain: number;
    receiver_gain: number;
    range_investment: number;
  } | null;
  effective_radius: number;
  current_emission_intensity: number;
  signals_emitted_count: number;
  signals_received_count: number;
  last_signal_emitted: number;
  received_signal_intensity: number;
  received_dir_x: number;
  received_dir_y: number;
  emit_suppressed: boolean;
  comm_energy_spent_total: number;
  controller_version?: string;
}

export interface RenderOrganism {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  role: EcologicalRole;
  strain: string;
  e: number;
  me: number;
  h: number;
  mh: number;
  age: number;
  gen: number;
  lin: number;
  st: string;
  inf: boolean;
  vr: number;
  spd: number;
  shp?: string;
  elg?: number;
  cr?: number;
  jaw?: number;
  fin?: number;
  arm?: number;
  hue?: number;
  trl?: [number, number][];
  morph_on?: boolean;
  oc?: number;
  ch?: number;
  th?: number;
  comm_on?: boolean;
  em?: number;
  rc?: number;
  rx?: number;
  ry?: number;
}

export interface RenderFood {
  id: number;
  x: number;
  y: number;
  k: number; // 0 = plant, 1 = carrion
  e: number;
}

export interface HistoryPoint {
  tick: number;
  population: number;
  herbivores: number;
  omnivores: number;
  carnivores: number;
  infected: number;
  strain_counts?: Record<string, number>;
  food_count: number;
  births_window: number;
  deaths_window: number;
  mutations_window: number;
  total_births: number;
  total_deaths: number;
  total_mutations: number;
  avg_energy: number;
  avg_age: number;
  avg_completed_lifespan: number | null;
  avg_lifespan: number;
  completed_lifespan_samples: number;
  avg_generation: number;
  current_max_generation: number;
  historical_max_generation: number;
  max_generation: number;
  avg_offspring: number;
  genetic_diversity: number;
  neural_diversity: number;
  behavioral_diversity?: number;
  neural_connection_density?: number;
  avg_speed: number;
  avg_body_size: number;
  avg_vision: number;
  avg_aggression: number;
  avg_disease_resistance: number;
  avg_temp_tolerance: number;
  avg_food_preference: number;
  ambient_temp: number;
  daylight: number;
  active_lineages: number;
  communication_enabled?: boolean;
  signals_per_tick?: number;
  signals_emitted_total?: number;
  active_signals_count?: number;
  avg_emission_intensity?: number;
  avg_signal_received?: number;
  mean_emission_gain?: number;
  mean_receiver_gain?: number;
  mean_range_investment?: number;
  comm_energy_per_tick?: number;
  total_suppressed_emissions?: number;
}

export interface WorldEvent {
  tick: number;
  kind: string;
  message: string;
}

export interface SimulationFrame {
  world_id?: string;
  frame_seq?: number;
  tick: number;
  running: boolean;
  speed_multiplier: number;
  tick_ms: number;
  sandbox_modified: boolean;
  last_error: string | null;
  world_width: number;
  world_height: number;
  brain_mode: "rule_based" | "neural";
  reproduction_mode: "asexual" | "sexual" | "hybrid";
  disease_enabled: boolean;
  environment: {
    ambient_temperature: number;
    daylight: number;
    season_phase: number;
    food_multiplier: number;
    crowding_factor: number;
    echo_summary?: EchoSummary;
    stellar_summary?: StellarSummary;
    communication_summary?: CommunicationSummary;
  };
  metrics: HistoryPoint | Record<string, never>;
  energy_ledger: Record<string, number>;
  death_causes: Record<string, number>;
  events: WorldEvent[];
  organisms: RenderOrganism[];
  foods: RenderFood[];
  terrain?: TerrainSummary;
  heatmaps?: HeatmapData;
}

export interface MorphologyLineageEntry {
  id: number;
  available?: boolean;
  generation?: number;
  alive?: boolean;
  morphology: {
    ocular_crest: number;
    chitin_shell: number;
    thermal_mantle: number;
  } | null;
}

export interface MorphologyDetails {
  enabled: boolean;
  genotype: {
    ocular_crest: number;
    chitin_shell: number;
    thermal_mantle: number;
  } | null;
  phenotype: {
    ocular_crest: number;
    chitin_shell: number;
    thermal_mantle: number;
    base_armor_reduction: number;
    chitin_armor_bonus: number;
    effective_armor_reduction: number;
    chitin_speed_penalty_fraction: number;
    effective_max_speed: number;
    chitin_move_cost_multiplier: number;
    effective_move_cost_factor: number;
    mantle_tolerance_bonus: number;
    effective_thermal_tolerance_width: number;
    ocular_maintenance_cost: number;
    chitin_maintenance_cost: number;
    mantle_maintenance_cost: number;
    total_maintenance_cost: number;
  };
  environmental: {
    effective_illumination: number;
    low_light_activation: number;
    base_vision_radius: number;
    effective_vision_radius: number;
    ocular_vision_bonus: number;
  };
  lineage_history?: {
    parents: MorphologyLineageEntry[];
    offspring: MorphologyLineageEntry[];
    retained_dead_records: number;
  } | null;
}

export interface OrganismDetails {
  source_tick?: number | null;
  appearance?: { version: 1; cosmetic_seed: number };
  id: number;
  alive: boolean;
  x: number;
  y: number;
  vx: number;
  vy: number;
  energy: number;
  max_energy: number;
  health: number;
  max_health: number;
  age: number;
  max_age: number;
  generation: number;
  parent_ids: number[];
  lineage_id: number;
  strain_id: string;
  offspring_count: number;
  behavior_state: string;
  role: EcologicalRole;
  infected: boolean;
  infection_ticks: number;
  kills: number;
  food_eaten: number;
  energy_gained_total: number;
  energy_spent_total: number;
  distance_traveled: number;
  mutations_from_parent: number;
  cause_of_death: string | null;
  death_tick: number | null;
  reproduction_cooldown: number;
  trail: [number, number][];
  memory_food: { x: number; y: number; strength: number } | null;
  genome: Record<string, number | number[] | Record<string, number> | null>;
  phenotype: Record<string, number | string | boolean>;
  morphology?: MorphologyDetails;
  communication?: CommunicationDetails;
  neural_inputs: number[];
  neural_hidden: number[];
  neural_outputs: number[];
  internal_memory?: number[];
  neural_complexity?: {
    total_params: number;
    active_connections: number;
    connection_density: number;
    mean_abs_weight: number;
    recurrent: boolean;
    memory_size: number;
  } | null;
}

export interface SimulationConfig {
  seed: number;
  fixed_dt: number;
  world: {
    width: number;
    height: number;
    grid_cell_size: number;
    initial_population: number;
    initial_predators: number;
    initial_omnivores: number;
    max_population: number;
    carrying_capacity_soft: number;
    initial_food: number;
    max_food: number;
    food_regeneration_rate: number;
    food_energy_value: number;
    carnivore_predation_efficiency: number;
    carrion_enabled: boolean;
  };
  evolution: {
    reproduction_mode: "asexual" | "sexual" | "hybrid";
    mutation_rate: number;
    mutation_strength: number;
    neural_mutation_rate?: number | null;
    neural_mutation_strength?: number | null;
    connection_mutation_rate?: number;
    crossover_rate: number;
    maturity_age: number;
    reproduction_cooldown: number;
    reproduction_overhead_cost: number;
    mate_search_radius_multiplier: number;
  };
  environment: {
    terrain_enabled: boolean;
    water_coverage: number;
    fertile_coverage: number;
    hazard_coverage: number;
    base_temperature: number;
    temperature_variance: number;
    day_night_cycle_enabled: boolean;
    day_length_ticks: number;
    seasonal_cycle_enabled: boolean;
    season_length_ticks: number;
    seasonal_temp_amplitude: number;
    temperature_drift_per_1000_ticks: number;
    scarcity_event_tick: number | null;
    scarcity_food_multiplier: number;
    predator_intro_tick: number | null;
    predator_intro_count: number;
  };
  disease: {
    enabled: boolean;
    initial_infected: number;
    outbreak_tick: number | null;
    outbreak_count: number;
    base_infection_probability: number;
    transmission_radius: number;
    energy_drain_per_tick: number;
    mortality_rate_per_tick: number;
    base_recovery_rate_per_tick: number;
  };
  behavior: {
    brain_mode: "rule_based" | "neural";
    enable_grouping: boolean;
    enable_territoriality: boolean;
    enable_food_memory: boolean;
    max_acceleration: number;
    drag: number;
    rest_energy_discount: number;
  };
  neural: {
    input_size: number;
    hidden_size: number;
    output_size: number;
    architecture?: "feedforward" | "recurrent";
    sensory_mode?: "standard" | "extended";
    motor_mode?: "cartesian" | "heading_turn";
    memory_size?: number;
    connection_evolution?: boolean;
    initial_connection_density?: number;
    init_mode?: "random" | "behavior_informed";
    weight_init_std: number;
    neural_metabolic_cost: number;
  };
  analytics: {
    sample_interval_ticks: number;
    max_history_points: number;
    max_dead_records: number;
    species_cluster_threshold: number;
    trail_length: number;
  };
  echo_field?: {
    enabled: boolean;
    deposit_weight: number;
    decay_rate: number;
    diffusion_rate: number;
    regeneration_bias: number;
    max_intensity: number;
  };
  stellar_cycle?: {
    enabled: boolean;
    schedule_seed: number;
    repeat_sequence: boolean;
    era_order: string[];
    duration_variation_fraction: number;
    transition_fraction: number;
  };
  morphology?: {
    enabled: boolean;
    frozen: boolean;
    init_mode: "zero" | "balanced_variation" | "uniform";
    init_mean: number;
    init_std: number;
    mutation_rate: number | null;
    mutation_strength: number | null;
    ocular_vision_bonus_max: number;
    ocular_low_light_midpoint: number;
    ocular_maintenance_cost: number;
    chitin_armor_bonus_max: number;
    chitin_speed_penalty_max: number;
    chitin_movement_cost_max: number;
    chitin_maintenance_cost: number;
    mantle_tolerance_bonus_max: number;
    mantle_maintenance_cost: number;
  };
  communication?: {
    enabled: boolean;
    reception_enabled: boolean;
    max_intensity: number;
    transmission_radius: number;
    attenuation_power: number;
    signal_duration_ticks: number;
    emission_threshold: number;
    emission_energy_cost: number;
    sensory_maintenance_cost: number;
    max_active_signals: number;
    init_gain_mean: number;
    init_gain_std: number;
    mutation_rate: number | null;
    mutation_strength: number | null;
    frozen: boolean;
  };
}

export interface ScenarioPreset {
  id: string;
  name: string;
  description: string;
  hypothesis: string;
  recommended_ticks: number;
  custom_founders_mode: string | null;
  config: SimulationConfig;
}

export interface TraitDistribution {
  mean: number;
  std: number;
  min: number;
  max: number;
  bound_min?: number;
  bound_max?: number;
  bins: { start: number; end: number; count: number }[];
}

export interface LineageSummary {
  lineage_id: number;
  founder_role: EcologicalRole;
  founded_tick: number;
  strain_id?: string;
  total_members: number;
  living_count: number;
  max_generation: number;
  total_offspring: number;
  extinct_tick: number | null;
}

export interface AncestryNode {
  id: number;
  generation: number;
  role: EcologicalRole;
  alive: boolean;
  lineage_id: number;
  offspring_count: number;
  age: number;
  cause_of_death: string | null;
  mutations: number;
  speed: number;
  body_size: number;
  is_focus: boolean;
}

export interface AncestryTree {
  focus_id: number | null;
  lineage_id: number | null;
  nodes: AncestryNode[];
  edges: { source: number; target: number }[];
}

export interface RenderSettings {
  showVisionRadius: boolean;
  showEnergyBars: boolean;
  showTerrainGrid: boolean;
  showDayNightTint: boolean;
  showAtmosphere?: boolean;
  showCommunication?: boolean;
  reducedMotion?: boolean;
  showTrails: boolean;
  trackSelected: boolean;
  heatmapMode: HeatmapMode;
}

export type LostAgesEventSeverity = "normal" | "milestone" | "crisis" | "extinction";

export interface WorldHistoryEvent {
  event_id: number;
  tick: number;
  kind:
    | "stellar_era"
    | "lineage_emergence"
    | "lineage_extinction"
    | "role_extinction"
    | "global_extinction"
    | "population_peak"
    | "population_collapse"
    | "morphology_shift"
    | "communication_trend"
    | string;
  severity: LostAgesEventSeverity;
  title: string;
  detail: string;
  stellar_era: string;
  data: Record<string, unknown>;
  replay_available: boolean;
  exact_checkpoint: boolean;
  nearest_checkpoint_tick: number | null;
}

export interface ExtinctSpecimenSnapshot {
  id: number;
  generation: number;
  age: number;
  role: EcologicalRole;
  strain_id: string;
  cause_of_death: string | null;
  death_tick: number | null;
  offspring_count: number;
  render: RenderOrganism;
  genetics: Record<string, number>;
  morphology: {
    ocular_crest: number;
    chitin_shell: number;
    thermal_mantle: number;
  } | null;
  communication: {
    emission_gain: number;
    receiver_gain: number;
    range_investment: number;
  } | null;
  comm_stats: {
    signals_emitted_count: number;
    signals_received_count: number;
    comm_energy_spent_total: number;
  } | null;
}

export interface ExtinctLineageRecord {
  lineage_id: number;
  parent_lineage_id: number | null;
  founder_role: EcologicalRole;
  strain_id: string;
  first_observed_tick: number;
  last_observed_tick: number;
  peak_population: number;
  peak_population_tick: number;
  total_members: number;
  total_generations: number;
  total_offspring: number;
  cause_of_last_death: string | null;
  stellar_era_at_extinction: string;
  extinction_category: "lineage_extinction" | string;
  last_organism_id: number | null;
  specimen_retained: boolean;
  last_organism: ExtinctSpecimenSnapshot | null;
  peak_population_known?: boolean;
  specimen_verification_status?:
    | "verified_against_retained_record"
    | "archived_evicted_unretained"
    | "specimen_unavailable";
  replay_available: boolean;
  exact_checkpoint: boolean;
  nearest_checkpoint_tick: number | null;
}

export interface LostAgesPayload {
  tick: number;
  world_id: string;
  migrated_empty: boolean;
  peak_population_known?: boolean;
  baseline_tick?: number | null;
  total_events_recorded: number;
  total_extinct_lineages: number;
  active_lineages_count: number;
  role_counts: Record<string, number>;
  peak_population_seen: number;
  peak_population_tick: number;
  species_vs_lineage_note: string;
  integrity_scope_note?: string;
  timeline: {
    active_branch_id: string;
    parent_branch_id: string | null;
    fork_tick: number | null;
    earliest_tick: number;
    latest_tick: number;
    reconstructable_intervals: [number, number][];
    gaps: [number, number][];
    checkpoints: { tick: number; [key: string]: unknown }[];
    branches: { branch_id: string; parent_branch_id: string | null; fork_tick: number | null; active?: boolean; [key: string]: unknown }[];
  };
  events: WorldHistoryEvent[];
  extinct_lineages: ExtinctLineageRecord[];
}
