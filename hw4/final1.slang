//for this we are doing Jacobi iteration over Gauss Seidel iteration because its just easier to do and code, and also it doesn't depend on other values in the same iteration
//this is basically in charge of applying constant forces

[shader("compute")]
[numthreads(64, 1, 1)]
void predict(uint tid : SV_DispatchThreadID,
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
    //just keeping it like this since we are keeping it flat on a plane with no 3d yet
    velocities[tid] = old_velocities[tid];
    old_density[tid] = density[tid];


    
}

//this is in charge of figuring out interactions between grids
[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> velocities_in,
                         RWStructuredBuffer<float3> velocities_out,
                         StructuredBuffer<float3> density_in,
                         RWStructuredBuffer<float3> density_out,
                         RWStructuredBuffer<float3> old_density,
                         uniform int2 grid_size,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    float2 vertex = float2(tid % grid_size.x, tid / grid_size.x);

    //carries the densitys of the 2d grid of around the center current grid piece
    float3 topD = 0;
    float3 botD = 0;
    float3 leftD = 0;
    float3 rightD = 0;
    float3 centerDensityOld = old_density[tid];
    float3 diffStep = float3(0.1,0.1,0.1);
    int total = 0;
    
    //checks if there can exist a top down left and right grid peice
    if(vertex.x > 0){
        leftD = density_in[tid-1];
        total++;
    }
    if(vertex.x < grid_size.x-1){
        rightD = density_in[tid+1];
        total++;
    }
    if(vertex.y > 0){
        topD = density_in[tid-grid_size.x];
        total++;
    }
    if(vertex.y < grid_size.y-1){
        botD = density_in[tid+grid_size.x];
        total++;
    }

    //calculates a new density and sets it
    float3 centerDensityNew = (centerDensityOld + (diffStep*(topD + botD + leftD + rightD)))/(1 + (total*diffStep));
    density_out[tid] = centerDensityNew;

}

//in charge of collisions
[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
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
