[shader("compute")]
[numthreads(64, 1, 1)]

//this uses the kernels from hw4_2 but he just makes us redo this part since the other 2 are the same
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         uniform int2 grid_size,
                         uniform float2 spacing) {
    if (tid >= grid_size.x * grid_size.y) {
        return;
    }
    // TODO: HW 4.3. Your code below.
    //each is the (x,y) of a cloth veritex
    float2 vertex = float2(tid % grid_size.x, tid / grid_size.x);

    //gets the current particle from the the hypothetical 2d array
    //this is used to be able to access the 1d array stuff like inv_masses/positions_in/positions_out
    int p = int((vertex.y * grid_size.x) + vertex.x);

    //what is the most efficent way of doing this
    //well I can effectively check what forces I can implement on the particle by just looking at the x and y of the particle
    //the cloth shouldn't have any whole so by far I do feel this is the best approach
    //basically I can just find all of the forces all at once and use if statements to exclude the ones that are impossible based on the particles positon
    
    //this is the varible map
    /*    n2
       d1-n1-d2 
    w2-w1-p -e1-e2
       d3-s1-d4
          s2     */
    //honestly if you want a better explanation of how this logic works look at 4_2, this is basically that but on drugs
    if(inv_masses[p] != 0){ // checks for infinite mass particle
        //holds the change in distance for all of this directions
        float3 n1 = 0;
        float3 n2 = 0;
        float3 w1 = 0;
        float3 w2 = 0;
        float3 e1 = 0;
        float3 e2 = 0;
        float3 s1 = 0;
        float3 s2 = 0;
        float3 d1 = 0;
        float3 d2 = 0;
        float3 d3 = 0;
        float3 d4 = 0;

        //holds 1D location of all particles
        int n1V = int(((vertex.y-1) * grid_size.x) + (vertex.x));
        int n2V = int(((vertex.y-2) * grid_size.x) + (vertex.x));
        int w1V = int(((vertex.y) * grid_size.x) + (vertex.x-1));
        int w2V = int(((vertex.y) * grid_size.x) + (vertex.x-2));
        int e1V = int(((vertex.y) * grid_size.x) + (vertex.x+1));
        int e2V = int(((vertex.y) * grid_size.x) + (vertex.x+2));
        int s1V = int(((vertex.y+1) * grid_size.x) + (vertex.x));
        int s2V = int(((vertex.y+2) * grid_size.x) + (vertex.x));
        int d1V = int(((vertex.y-1) * grid_size.x) + (vertex.x-1));
        int d2V = int(((vertex.y-1) * grid_size.x) + (vertex.x+1));
        int d3V = int(((vertex.y+1) * grid_size.x) + (vertex.x-1));
        int d4V = int(((vertex.y+1) * grid_size.x) + (vertex.x+1));

        //this holds the number of particles affecting the core particle
        int total = 0;
        //holds the inverse weight of the center particle
        float centerW = inv_masses[p];

        /*      this template should work for all
        float3 d = positions_in[] - positions_in[p];
        n1 = (centerW/(centerW + inv_masses[])) * (length(d) - spacing.y) * (d/length(d));
        */

        //checks if vertex can have n1
        if(vertex.y > 0){
            float3 d = positions_in[n1V] - positions_in[p];
            n1 = (centerW/(centerW + inv_masses[n1V])) * (length(d) - spacing.y) * (d/length(d));
            total++;
        }
        //checks if vertex can have n2
        if(vertex.y > 1){
            float3 d = positions_in[n2V] - positions_in[p];
            n2 = (centerW/(centerW + inv_masses[n2V])) * (length(d) - (2*spacing.y)) * (d/length(d));
            total++;
        }
        //checks if vertex can have s1
        if(vertex.y < grid_size.y-1){
            float3 d = positions_in[s1V] - positions_in[p];
            s1 = (centerW/(centerW + inv_masses[s1V])) * (length(d) - spacing.y) * (d/length(d));
            total++;
        }
        //checks if vertex can have s2
        if(vertex.y < grid_size.y-2){
            float3 d = positions_in[s2V] - positions_in[p];
            s2 = (centerW/(centerW + inv_masses[s2V])) * (length(d) - (2*spacing.y)) * (d/length(d));
            total++;
        }
        //checks if vertex can have w1
        if(vertex.x > 0){
            float3 d = positions_in[w1V] - positions_in[p];
            w1 = (centerW/(centerW + inv_masses[w1V])) * (length(d) - spacing.x) * (d/length(d));
            total++;
        }
        //checks if vertex can have w2
        if(vertex.x > 1){
            float3 d = positions_in[w2V] - positions_in[p];
            w2 = (centerW/(centerW + inv_masses[w2V])) * (length(d) - (2*spacing.x)) * (d/length(d));
            total++;
        }
        //checks if vertex can have e1
        if(vertex.x < grid_size.x-1){
            float3 d = positions_in[e1V] - positions_in[p];
            e1 = (centerW/(centerW + inv_masses[e1V])) * (length(d) - spacing.x) * (d/length(d));
            total++;
        }
        //checks if vertex can have e2
        if(vertex.x < grid_size.x-2){
            float3 d = positions_in[e2V] - positions_in[p];
            e2 = (centerW/(centerW + inv_masses[e2V])) * (length(d) - (2*spacing.x)) * (d/length(d));
            total++;
        }
        //checks if vertex can have d1
        if(vertex.y > 0 && vertex.x > 0){
            float3 d = positions_in[d1V] - positions_in[p];
            d1 = (centerW/(centerW + inv_masses[d1V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }
        //checks if vertex can have d2
        if(vertex.y > 0 && vertex.x < grid_size.x-1){
            float3 d = positions_in[d2V] - positions_in[p];
            d2 = (centerW/(centerW + inv_masses[d2V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }
        //checks if vertex can have d3
        if(vertex.y < grid_size.y-1 && vertex.x > 0){
            float3 d = positions_in[d3V] - positions_in[p];
            d3 = (centerW/(centerW + inv_masses[d3V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }
        //checks if vertex can have d4
        if(vertex.y < grid_size.y-1 && vertex.x < grid_size.x-1){
            float3 d = positions_in[d4V] - positions_in[p];
            d4 = (centerW/(centerW + inv_masses[d4V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }
        positions_out[p] = positions_in[p] + ((n1+n2+s1+s2+w1+w2+e1+e2+d1+d2+d3+d4)/total);
    }else{
        positions_out[p] = positions_in[p];
    }
}
