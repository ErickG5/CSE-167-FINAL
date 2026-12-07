[shader("compute")]
[numthreads(64, 1, 1)]


void predict(uint tid : SV_DispatchThreadID,
             // Updated position
             RWStructuredBuffer<float3> positions,
             // Store the position before update
             RWStructuredBuffer<float3> old_positions,
             RWStructuredBuffer<float3> velocities,
             RWStructuredBuffer<float3> old_velocities,
             RWStructuredBuffer<float3> density,
             RWStructuredBuffer<float3> old_density,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float3> velocities_in,
                         RWStructuredBuffer<float3> velocities_out,
                         StructuredBuffer<float3> density_in,
                         RWStructuredBuffer<float3> density_out,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    
    

}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float3> old_velocities,
                     RWStructuredBuffer<float3> density,
                     StructuredBuffer<float3> old_density,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
}
