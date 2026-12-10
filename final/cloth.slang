[shader("compute")]
[numthreads(64, 1, 1)]

//this kernel is in charge of applying gravity
void predict(uint tid : SV_DispatchThreadID,
             // Updated position
             RWStructuredBuffer<float3> positions,
             // Store the position before update
             RWStructuredBuffer<float3> old_positions,
             RWStructuredBuffer<float3> velocities,
             StructuredBuffer<float> inv_masses,
             uniform uint num_particles,
             uniform float time,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    //each TID corresponds to a different particle
    uint p = tid;
    //these contain the starting/old velocities and particles
    //the starting value in the vectors are the starting velocity/positions of these particles
    float3 pOld = positions[p];
    old_positions[p] = pOld;
    //checks for infinite mass particle
    if(inv_masses[p] != 0){
        float3 vOld = velocities[p];

        //sets up gravity variable for easier use later
        float3 gravity = float3(0,-9.8,0);

        float3 windVelocity = float3(7.0, 0.0, 0.0);

        float phase1 = 6.0 * pOld.x - 8.0 * time;
        float phase2 = 11.0 * pOld.x - 13.0 * time;

        float flutter =
            0.8 * sin(phase1) +
            0.25 * sin(phase2);

        windVelocity.z = flutter;
        float drag = 3.0;
        float3 windAccel = drag * (windVelocity - vOld);

        // the gist of these equations is that instead of using the newtonian equations that have like x0 and v0 these specifically
        // let us just add to the old existing positon and velocity values without needing the start positions to get the new velocity and position stuff
        // new velocity = old velocity + gravity * change in time
        float3 vNew = vOld + (gravity + windAccel) * dt;        
        //new position = old posiiton + new velocity * change in time
        float3 pNew = pOld + (vNew * dt);

        //updates velocities and positions vector
        positions[p] = pNew;
        velocities[p] = vNew;
    }
}

//tldr what this does is that basically makes the string elastic
//if the particles are greater then their rest distance apart they are pushed back together
//if they are too close together they are nudged apart
//this uses inverse math because the professor decided to be nice and make it easier for us to do jacobi iteration which is the equation we are using
[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<float> rest_lengths,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below
    //each p is a particle, I assume we can access neighboring particles by adding to it or subtracting from it
    uint p = tid;

    //checks for 3 possible situations that the particle could be in
    //if particle is in the middle of two particles
    //if particle only has a right neighbor
    //if particle only has left neighbor
    if(inv_masses[p] != 0){ // checks for infinite mass particle
        if(p == 0){//does it for the starting particle
            float3 dRight = positions_in[p+1] - positions_in[p];
            float restLengthRight = rest_lengths[p];
            //o -[0]- o -[1]- o -[2]- o this is how rest_lengths work
            float centerW = inv_masses[p];
            float rightW = inv_masses[p+1];

            float3 changeRight = (centerW/(centerW + rightW)) * (length(dRight) - restLengthRight) * (dRight/length(dRight));

            positions_out[p] = positions_in[p] + changeRight;
        }else if(p == num_particles-1){//does it for the last particle
            float3 dLeft = positions_in[p-1] - positions_in[p];
            float restLengthLeft = rest_lengths[p-1];
            float centerW = inv_masses[p];
            float leftW = inv_masses[p-1];

            float3 changeLeft = (centerW/(centerW + leftW)) * (length(dLeft) - restLengthLeft) * (dLeft/length(dLeft));

            positions_out[p] = positions_in[p] + changeLeft;
        }else{//does it for any in between particle
            float3 dRight = positions_in[p+1] - positions_in[p];
            float3 dLeft = positions_in[p-1] - positions_in[p];
            float restLengthRight = rest_lengths[p];
            float restLengthLeft = rest_lengths[p-1];
            float centerW = inv_masses[p];
            float rightW = inv_masses[p+1];
            float leftW = inv_masses[p-1];

            float3 changeRight = (centerW/(centerW + rightW)) * (length(dRight) - restLengthRight) * (dRight/length(dRight));
            float3 changeLeft = (centerW/(centerW + leftW)) * (length(dLeft) - restLengthLeft) * (dLeft/length(dLeft));

            positions_out[p] = positions_in[p] + ((changeRight + changeLeft)/2);
        }
    }else{
        positions_out[p] = positions_in[p];
    }

}

//this basically has you take values from positions and old_positions and create a velocity value from that and also check for floor clipping
[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    uint p = tid;

    float3 pOld = old_positions[p];
    float3 pNew = positions[p];

    //has to be before for velocity calc because this fixes floor clip
    if(pNew.y < -0.97 && inv_masses[p] != 0){
        pNew.y = -0.97;
    }

    float3 vNew = (pNew - pOld)/dt;
    positions[p] = pNew;

    velocities[p] = vNew;
}
