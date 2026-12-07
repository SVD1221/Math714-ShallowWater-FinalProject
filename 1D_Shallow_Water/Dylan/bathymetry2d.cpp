#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>

using namespace std;

// g++ bathymetry2d.cpp -o bathymetry2d

// 2D Shallow Water equations with Bathymetry
// h_t + (hu)_x + (hv)_y = 0
// (hu)_t + (huu + 0.5ghh)_x + (huv)_y = -ghb_x
// (hv)_t + (huv)_x + (hvv + 0.5ghh)_y = -ghb_y
// ICs: h(x, y, 0) = h_0 & u(x, y, 0) = u_0 & v(x, y, 0) = v_0
// BCs: periodic
//
// q = (h, hu, hv)
// F(q) = (hu, hu^2/h + 0.5 g h^2, huhv/h)       (x flux)
// G(q) = (hv, huhv/h, hv^2/h + 0.5 g h^2)       (y flux)
// Lax-Friedrich:
//   F_{i+1/2,j} = 0.5*(F_ij + F_i+1,j) - 0.5 s_x*(q_i+1,j - q_ij)
//   G_{i,j+1/2} = 0.5*(G_ij + G_i,j+1) - 0.5 s_y*(q_i,j+1 - q_ij)
//   q_ij^{n+1} = q_ij - dt/dx*(F_{i+1/2,j} - F_{i-1/2,j}) - dt/dy*(G_{i,j+1/2} - G_{i,j-1/2}) + dt*S_ij

const float g = 9.8;
const float pi = 3.14159265f;

int idx(int i, int j, int Nx, int Ny)
{
    return (((j % Ny) + Ny) % Ny) * Nx + (((i % Nx) + Nx) % Nx);
}

void writeTo(ofstream *file, const vector<float> &vec, int Nx, int Ny)
{
    for (int j = 0; j < Ny; j++){
        for (int i = 0; i < Nx; i++){
            *file << vec[j*Nx + i] << " ";
        }
        *file << "\n";
    }
}

float speed_x(const vector<float> &q) { 
    return fabs(q[1]/q[0]) + sqrt(g*q[0]); 
}
float speed_y(const vector<float> &q) { 
    return fabs(q[2]/q[0]) + sqrt(g*q[0]); 
}

// physical fluxes
vector<float> flux_x(const vector<float> &q)
{
    return {q[1], q[1]*q[1]/q[0] + 0.5f*g*q[0]*q[0], q[1]*q[2]/q[0]};
}
vector<float> flux_y(const vector<float> &q)
{
    return {q[2], q[1]*q[2]/q[0], q[2]*q[2]/q[0] + 0.5f*g*q[0]*q[0]};
}

void solve(vector<float> h0, vector<float> u0, vector<float> v0, vector<float> b,
           float delta_x, float delta_y, float delta_t, int Nx, int Ny,
           int iterations, int output_every)
{
    const float nu_x = delta_t/delta_x;
    const float nu_y = delta_t/delta_y;
    const int num_point = Nx*Ny;

    vector<float> w(num_point, 0);   // free surface
    vector<float> u(num_point, 0);
    vector<float> v(num_point, 0);

    // curr_q[p] = {h, hu, hv}, p = j*Nx + i
    vector<vector<float>> curr_q(num_point, vector<float>(3));
    vector<vector<float>> next_q(num_point, vector<float>(3));
    vector<vector<float>> Fx_half(num_point, vector<float>(3));   // F_{i+1/2,j}
    vector<vector<float>> Fy_half(num_point, vector<float>(3));   // G_{i,j+1/2}

    for (int p = 0; p < num_point; p++){
        curr_q[p] = {h0[p], h0[p]*u0[p], h0[p]*v0[p]};
    }

    // save bathymetry
    ofstream bfile("output/bathy2d.txt");
    writeTo(&bfile, b, Nx, Ny);

    for (int n = 0; n <= iterations; n++){
        // write to file
        if (n % output_every == 0){
            float max_cfl = 0;
            for (int p = 0; p < num_point; p++){
                w[p] = curr_q[p][0] + b[p];
                u[p] = curr_q[p][1]/curr_q[p][0];
                v[p] = curr_q[p][2]/curr_q[p][0];
                max_cfl = max(max_cfl, delta_t*(speed_x(curr_q[p])/delta_x + speed_y(curr_q[p])/delta_y));
            }
            if (!(max_cfl < 1)) cerr << "warning: step " << n << " CFL = " << max_cfl << " (need < 1), reduce delta_t\n";

            ofstream file("output/bathymetry2d/lax_friedrich" + to_string(n/output_every) + ".txt");
            writeTo(&file, w, Nx, Ny);
            writeTo(&file, u, Nx, Ny);
            writeTo(&file, v, Nx, Ny);
            file.close();
        }

        if (n == iterations) break;

        // numerical fluxes at the interfaces j+1/2 and i+1/2 with periodic domain
        for (int j = 0; j < Ny; j++){
            for (int i = 0; i < Nx; i++){
                int p  = idx(i, j, Nx, Ny);
                int p_east = idx(i+1, j, Nx, Ny);   
                int p_north = idx(i, j+1, Nx, Ny);

                float sx = max(speed_x(curr_q[p]), speed_x(curr_q[p_east]));
                float sy = max(speed_y(curr_q[p]), speed_y(curr_q[p_north]));

                vector<float> Fp = flux_x(curr_q[p]);
                vector<float> Fe = flux_x(curr_q[p_east]);
                vector<float> Gp = flux_y(curr_q[p]);
                vector<float> Gn = flux_y(curr_q[p_north]);

                for (int k = 0; k < 3; k++){
                    Fx_half[p][k] = 0.5f*(Fp[k] + Fe[k]) - 0.5f*sx*(curr_q[p_east][k] - curr_q[p][k]);
                    Fy_half[p][k] = 0.5f*(Gp[k] + Gn[k]) - 0.5f*sy*(curr_q[p_north][k] - curr_q[p][k]);
                }
            }
        }

        // update
        for (int j = 0; j < Ny; j++){
            for (int i = 0; i < Nx; i++){
                int p  = idx(i, j, Nx, Ny);
                int p_west = idx(i-1, j, Nx, Ny);
                int p_south = idx(i, j-1, Nx, Ny);

                float b_x = (b[idx(i+1, j, Nx, Ny)] - b[p_west])/(2*delta_x);   // centered difference
                float b_y = (b[idx(i, j+1, Nx, Ny)] - b[p_south])/(2*delta_y);  // centered difference

                next_q[p][0] = curr_q[p][0] - nu_x*(Fx_half[p][0] - Fx_half[p_west][0])
                                            - nu_y*(Fy_half[p][0] - Fy_half[p_south][0]);
                next_q[p][1] = curr_q[p][1] - nu_x*(Fx_half[p][1] - Fx_half[p_west][1])
                                            - nu_y*(Fy_half[p][1] - Fy_half[p_south][1])
                                            - delta_t*g*curr_q[p][0]*b_x;
                next_q[p][2] = curr_q[p][2] - nu_x*(Fx_half[p][2] - Fx_half[p_west][2])
                                            - nu_y*(Fy_half[p][2] - Fy_half[p_south][2])
                                            - delta_t*g*curr_q[p][0]*b_y;
            }
        }

        curr_q = next_q;
    }
}

int main()
{
    const int Nx = 100;
    const int Ny = 100;
    const int T = 1000;
    const int output_every = 10;          // write every Nth step to file
    const float delta_x = 1./Nx;          
    const float delta_y = 1./Ny;
    const float delta_t = 0.0005;         // need dt*(s_x/dx + s_y/dy) < 1

    vector<float> w0(Nx*Ny);
    vector<float> u0(Nx*Ny);
    vector<float> v0(Nx*Ny);
    vector<float> b(Nx*Ny);
    vector<float> h0(Nx*Ny);

    for (int j = 0; j < Ny; j++){
        for (int i = 0; i < Nx; i++){
            int p = j*Nx + i;
            float x = i*delta_x;
            float y = j*delta_y;

            float r2 = (x - 0.3)*(x - 0.3) + (y - 0.5)*(y - 0.5);
            w0[p] = 0.5*exp(-r2/(2*0.08*0.08));
            b[p] = 0.5*sin(pi*x)*sin(pi*y) - 1;   
            h0[p] = w0[p] - b[p];

            u0[p] = 0;
            v0[p] = 0;
        }
    }

    solve(h0, u0, v0, b, delta_x, delta_y, delta_t, Nx, Ny, T, output_every);

    return 0;
}
