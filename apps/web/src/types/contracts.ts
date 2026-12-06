// Mirrors shared/contracts/*.schema.json and services/api. Do not diverge:
// contract changes are agreed with Person 1 first, then mirrored here.

export type JobState = 'validating' | 'queued' | 'reconstructing' | 'texturing' | 'ready' | 'failed';

export interface ApiError {
  code: string;
  stage: string;
  message: string;
  /** Local experimental error evidence only; production errors keep the base contract. */
  preview_view_states?: PreviewMetadata['view_states'];
}

export interface JobStatus {
  job_id: string;
  status: JobState;
  stage: JobState;
  created_at: string;
  updated_at: string;
  elapsed_ms: number;
  error: ApiError | null;
  history: JobState[];
}

/** model.schema.json (subset the UI reads). */
export interface ModelArtifact {
  schema_version: '1.0';
  model_id: string;
  subject_id: string;
  coordinate_system: 'RH_Y_UP_Z_FORWARD';
  mesh: {
    url: string;
    format?: 'glb' | 'gltf' | 'obj';
    vertex_count: number;
    face_count: number;
    topology_id?: string | null;
    vertex_order_hash?: string | null;
  };
  texture: {
    url: string | null;
    source: 'projected_user_photos' | 'provided_texture' | 'none';
    uv_available?: boolean;
  };
  landmarks: { url: string | null; coordinate_space?: 'mesh' | 'image' | 'normalized_image' };
  scale: {
    unit: 'mm_estimated';
    mm_to_world: number | null;
    source: 'pending_calibration' | 'estimated_ipd_assumption' | 'calibrated_reference' | 'other';
    notes?: string | null;
  };
  created_at?: string | null;
}

export interface PreviewExperimentalInfo {
  banner: string;
  review_status: string;
  production_allowed: boolean;
  likeness_review: string;
  ground_truth_3d: boolean;
  reference_kind: string;
  readonly_reason: string;
}

export interface PreviewViewValidation {
  accepted: boolean;
  issues: string[];
  yaw_deg?: number | null;
  sharpness?: number | null;
  brightness?: number | null;
  original_size?: [number, number];
  working_size?: [number, number];
  normalizer_source?: string;
  visible_landmarks?: number;
  visible_face_anchors?: number;
  visible_nose_points?: number;
}

export interface PreviewMetadata {
  experimental_banner?: string;
  review_status?: string;
  production_allowed?: boolean;
  likeness_review?: string;
  ground_truth_3d?: boolean;
  reference_kind?: string;
  weights_sha256?: string;
  mapping_sha256?: string;
  mapping_review_status?: string;
  device?: string;
  person_conditioned?: boolean;
  shape_norm?: number;
  nose_refinement?: string;
  nose_tools_disabled_reason?: string;
  quality_tier?: 'quick_preview' | 'nose_profile_supported';
  provided_views?: string[];
  not_provided_views?: string[];
  profile_support_views?: string[];
  view_states?: Record<string, {
    state: 'not_provided' | 'provided_and_accepted' | 'provided_but_skipped' | 'provided_but_rejected';
    issues?: string[]; hint?: string | null; yaw_deg?: number | null;
  }>;
  source_views?: string[];
  skipped_views?: Record<string, { issues?: string[]; message?: string }>;
  view_validations?: Record<string, PreviewViewValidation>;
  timings?: Record<string, number>;
  texture?: {
    occupied_texels?: number;
    photo_texels?: number;
    photo_fraction?: number;
    fallback_fraction?: number;
    observed_fraction?: number;
    alternate_view_fraction?: number;
    synthetic_fraction?: number;
    unobserved_fraction?: number;
    atlas_dimensions?: [number, number];
    resampling_method?: string;
    region_coverage?: Record<string, number>;
    region_breakdown?: Record<string, {
      observed: number;
      alternate_view: number;
      synthetic: number;
      unobserved: number;
    }>;
  };
  contour_refinement?: {
    enabled?: boolean;
    applied?: boolean;
    reason?: string;
    contour_weight?: number;
    nose_nme_relative_change_pct?: number;
  };
  texture_completion?: {
    enabled?: boolean;
    synthetic_texture?: boolean;
    texture_provenance?: string;
    skin_donor_pixels?: number;
    hair_donor_pixels?: number;
    skin_donor_status?: string;
    hair_donor_status?: string;
    completed_atlas?: string;
    provenance_map?: string;
    coverage_map?: string;
    atlas_dimensions?: [number, number];
  };
  mesh?: {
    vertex_count?: number;
    face_count?: number;
    vertex_order_hash?: string;
  };
  mesh_integrity?: {
    collapsed_faces?: number;
    inverted_relative_to_reference?: number;
    invalid_vertex_normals?: number;
  };
  scale?: {
    unit: string;
    mm_to_world: number | null;
    source: string;
  };
}

export interface ReconstructionResult {
  job_id: string;
  status: 'ready';
  elapsed_ms: number;
  /** API-relative URLs, e.g. baseline_glb, texture, landmarks, nose_regions, masks, model. */
  artifacts?: Record<string, string>;
  model?: ModelArtifact;
  capabilities?: {
    editable_mesh: boolean;
    photo_projected_texture: boolean;
    nose_tools: string[];
  };
  experimental?: PreviewExperimentalInfo;
  /** Set only by the mock client. The UI must label such results as mock. */
  mock?: true;
}

export interface Health {
  status: 'ok';
  model_status: 'not_ready' | 'adapter_configured';
  adapter_available: boolean;
  code: string | null;
  experimental_preview?: boolean;
  review_status?: string;
  production_allowed?: boolean;
  banner?: string;
}

/** Field names match the multipart fields of POST /api/v1/reconstruct. */
export interface ReconstructionFiles {
  front: File;
  right_45: File;
  left_45: File;
  right_profile?: File;
  left_profile?: File;
  video?: File;
}

export interface NoseParameters {
  dorsal_hump_mm: number;
  tip_projection_mm: number;
  tip_rotation_deg: number;
  tip_width_mm: number;
  alar_width_mm: number;
  bridge_width_mm: number;
}
