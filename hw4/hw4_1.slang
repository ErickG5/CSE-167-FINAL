[shader("compute")]
[numthreads(64, 1, 1)]
void compute_main(uint tid : SV_DispatchThreadID,
                  RWStructuredBuffer<float3> positions,
                  RWStructuredBuffer<float3> velocities,
                  uniform uint num_particles,
                  // time step size
                  uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.1. Your code below.
    //each TID corresponds to a different particle
    uint p = tid;

    //these contain the starting/old velocities and particles
    //the starting value in the vectors are the starting velocity/positions of these particles
    float3 pOld = positions[p];
    float3 vOld = velocities[p];

    //sets up gravity variable for easier use later
    float3 gravity = float3(0,-9.8,0);

    //the gist of these equations is that instead of using the newtonian equations that have like x0 and v0 these specifically
    //let us just add to the old existing positon and velocity values without needing the start positions to get the new velocity and position stuff
    //new velocity = old velocity + gravity * change in time
    float3 vNew = vOld + (gravity * dt);
    //new position = old posiiton + new velocity * change in time
    float3 pNew = pOld + (vNew * dt);

    //checking if the particle is touching the floor to reverse velocity to make it bounce
    //we define floor as -0.97, technically its -1 but he wants us to do it in this way
    if(pNew.y < -0.97){
        vNew.y = -vNew.y;
        pNew.y = -0.97;
    }

    //updates velocities and positions vector
    positions[p] = pNew;
    velocities[p] = vNew;


}
