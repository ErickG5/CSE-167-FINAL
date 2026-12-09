//for this we are doing Jacobi iteration over Gauss Seidel iteration because its just easier to do and code, and also it doesn't depend on other values in the same iteration
//this is basically in charge of applying constant forces

[shader("compute")]
[numthreads(64, 1, 1)]
void predict(uint tid : SV_DispatchThreadID,
             RWStructuredBuffer<float3> velocities,
             RWStructuredBuffer<float3> old_velocities,
             RWStructuredBuffer<float3> density,
             RWStructuredBuffer<float3> old_density,
             uniform float3 spacing,
             uniform int3 grid_size,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }

    float3 vertex =float3(tid %grid_size.x,(tid/grid_size.x)% grid_size.y, (tid/grid_size.x)* grid_size.y);

    //this gives us the x and z(2d in 3d) that allows us to sample it later
    //this is an actual distance thingymajob
    float sX = vertex.x - velocities[tid].x * dt / spacing.x;
    float sY = vertex.y - velocities[tid].y * dt / spacing.y;
    float sZ = vertex.z - velocities[tid].z * dt / spacing.z;

    //makes sure they don't go beyond buffer
    //this also makes it so we aren't calculating anything beyond our grid
    sX = clamp(sX,0,float(grid_size.x -1));
    sY = clamp(sY,0,float(grid_size.y -1));
    sY = clamp(sZ,0,float(grid_size.z -1));

    //this is for density advection
    //gets the closest grid spaces and their densities
    float3 A = float3(floor(sX),floor(sY),floor(sZ));
    float3 B = float3(ceil(sX),floor(sY),floor(sZ));
    float3 C = float3(floor(sX),ceil(sY),floor(sZ));
    float3 D = float3(ceil(sX),ceil(sY),floor(sZ));
    float3 E = float3(floor(sX),floor(sY),ceil(sZ));
    float3 F = float3(ceil(sX),floor(sY),ceil(sZ));
    float3 G = float3(floor(sX),ceil(sY),ceil(sZ));
    float3 H = float3(ceil(sX),ceil(sY),ceil(sZ));

    int layerSize = grid_size.x * grid_size.y;

    float3 AD = density[A.x + A.y * grid_size.x + A.z * layerSize];
    float3 BD = density[B.x + B.y * grid_size.x + B.z * layerSize];
    float3 CD = density[C.x + C.y * grid_size.x + C.z * layerSize];
    float3 DD = density[D.x + D.y * grid_size.x + D.z * layerSize];
    float3 ED = density[E.x + E.y * grid_size.x + E.z * layerSize];
    float3 FD = density[F.x + F.y * grid_size.x + F.z * layerSize];
    float3 GD = density[G.x + G.y * grid_size.x + G.z * layerSize];
    float3 HD = density[H.x + H.y * grid_size.x + H.z * layerSize];

    

    //gets percentages betweent the variables
    float w = sX - floor(sX);
    float h = sY - floor(sY);
    float f = sZ - floor(sZ);

    float3 topRow = (AD* (1- w)) + (BD * (w));
    float3 botRow = (CD* (1- w)) + (DD * (w));

    //uses the values we got from topRow and botRow and the interpolates them
    float3 down = (topRow*(1-h)) + (botRow*(h));

    //now doing the same but for velocity advection
    //gets the closest grid spaces and their densities
    float2 q = float2(floor(sX), floor(sY));
    float3 qV = velocities[int(q.y) *grid_size.x + int(q.x)];
    float2 e = float2(ceil(sX), floor(sY));
    float3 eV = velocities[int(e.y) *grid_size.x + int(e.x)];
    float2 a = float2(floor(sX), ceil(sY));
    float3 aV = velocities[int(a.y) *grid_size.x + int(a.x)];
    float2 s = float2(ceil(sX), ceil(sY));
    float3 sV = velocities[int(s.y) *grid_size.x + int(s.x)];

    float3 tRow = (qV* (1- w)) + (eV * (w));
    float3 bRow = (aV* (1- w)) + (sV * (w));

    //uses the values we got from topRow and botRow and the interpolates them
    float3 downV = (tRow*(1-h)) + (bRow*(h));

    //just keeping it like this since we are keeping it flat on a plane with no 3d yet
    old_velocities[tid] = downV;
    old_density[tid] = down;


    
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
                         RWStructuredBuffer<float> divergence,
                         StructuredBuffer<float> pressure_in,
                        RWStructuredBuffer<float> pressure_out,
                         uniform float3 spacing,
                         uniform int3 grid_size,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    float3 vertex =float3(tid %grid_size.x,(tid/grid_size.x)% grid_size.y, (tid/grid_size.x)* grid_size.y);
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

    //now we solve for divergence
    //divergence is essentially figuring out if more velocity is going into the cell then leaving it
    //if this is the case it is basically compressing, if not it is expanding
    //since this fluid in incompressible, we need to take into account the pushback basically
    float3 leftV= 0;
    float3 rightV = 0;
    float3 topV = 0;
    float3 botV = 0;

    if (vertex.x >0){
        leftV = velocities_in[tid -1];
    }
    if (vertex.x <grid_size.x -1){
        rightV = velocities_in[tid + 1];
    }
    if (vertex.y >0){
        topV = velocities_in[tid - grid_size.x];
    }
    if (vertex.y < grid_size.y - 1){
        botV = velocities_in[tid + grid_size.x];
    }
    
    float div =(rightV.x -leftV.x)/(2.0 * spacing.x)+ (botV.z - topV.z) /(2.0 * spacing.y);
    //sets the divergence to the one we found, techmically doing this in this kernel is kind of wasteful but I didn't want to waste time debugging
    divergence[tid] = div;

    //now we get the pressure value which tells us how much this is compressing or expanding
    //this kernel is bascially in charge of figuring out the actual pressure values
    float leftP = 0;
    float rightP = 0;
    float topP = 0;
    float botP = 0;

    int totalPressure = 0;
    if (vertex.x > 0) {
        leftP =pressure_in[tid - 1];
        totalPressure++;
    }

    if (vertex.x <grid_size.x - 1) {
        rightP = pressure_in[tid + 1];
        totalPressure++;
    }

    if (vertex.y > 0) {
        topP = pressure_in[tid - grid_size.x];
        totalPressure++;
    }

    if (vertex.y <grid_size.y - 1) {
        botP = pressure_in[tid + grid_size.x];
        totalPressure++;
    }

    float h2 = spacing.x * spacing.x;
    float newPressure =(leftP +rightP + topP + botP -h2 * div)/ float(totalPressure);

    pressure_out[tid] = newPressure;

    //now we need to take into account pressure caused by velocity and correct it



}

//in charge of collisions
[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float3> old_velocities,
                     RWStructuredBuffer<float3> density,
                     StructuredBuffer<float3> old_density,
                     StructuredBuffer<float> pressure,
                    uniform float3 spacing,
                    uniform int3 grid_size,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    float3 vertex =float3(tid %grid_size.x,(tid/grid_size.x)% grid_size.y, (tid/grid_size.x)* grid_size.y);

    //we are basically trying to figure out in this part how pressure is affecting velocity and updating it to match that
    float centerP = pressure[tid];

    float leftP =centerP;
    float rightP = centerP;
    float topP = centerP;
    float botP = centerP;

    //getting pressure values
    if(vertex.x > 0){
        leftP = pressure[tid -1];
    }
    if(vertex.x < grid_size.x - 1){
        rightP =pressure[tid + 1];
    }
    if(vertex.y> 0){
        topP = pressure[tid- grid_size.x];
    }
    if(vertex.y < grid_size.y- 1){
        botP = pressure[tid +grid_size.x];
    }

    //we are solving for the pressure gradient here, and that is basically asking which way is pressure increasing
    //basically we are subtracting the right side pressure by the left side pressure and figuring out which way it leans more
    //then dividing it by basically the distance between it to get a rate
    float gradX =(rightP -leftP)/(2.0 *spacing.x);
    float gradZ =(botP -topP) / (2.0 *spacing.y);

    float3 v =old_velocities[tid];

    //we do this because fluid should be pushed away from increasing pressure
    v.x -= gradX;
    v.z -= gradZ;

    //fluid near walls apparently becomes close to 0 because of friction
    if (vertex.x == 0 || vertex.x == grid_size.x - 1){
        v.x = 0;
    }
    if (vertex.y == 0 || vertex.y == grid_size.y - 1){
        v.z = 0;
    }

    //then we update it
    velocities[tid] = v;
}
