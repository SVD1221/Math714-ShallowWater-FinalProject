#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>

using namespace std;

// g++ bathymetry.cpp -o bathymetry

// Shallow Water equations with Bathymetry
// h_t + (hu)_x = 0
// (hu)_t + (huu + 0.5ghh)_x = -ghb_x
// ICs: h(x, 0) = h_0 & u(x, 0) = u_0
// BCs: periodic
//
// q = (h, hu),  F(q) = (hu, hu^2/h + 0.5 g h^2),  S(q) = (0, -g h b_x)
// Lax-Friedrich:
//   F_{j+1/2} = 0.5*(F_j + F_{j+1}) - 0.5 s_{j+1/2}*(q_{j+1} - q_j)
//   q_j^{n+1} = q_j^n - dt/dx*(F_{j+1/2} - F_{j-1/2}) + dt*S_j

const float g = 9.8;
const float pi = 3.14159265f;

void writeTo(ofstream *file, vector<float> *vec)
{
    for (int i = 0; i < (int)(*vec).size(); i++){
        *file << (*vec)[i] << " ";
    }
    *file << "\n";
}

float speed(const vector<float> &q)
{
    return fabs(q[1]/q[0]) + sqrt(g*q[0]); //fabs = floating-point abs
}

// physical flux
vector<float> flux(const vector<float> &q)
{
    return {q[1], q[1]*q[1]/q[0] + 0.5f*g*q[0]*q[0]};
}

void solve(vector<float> h0, vector<float> u0, vector<float> b, float delta_x, float delta_t, int num_point, int iterations)
{
    const float nu = delta_t/delta_x;

    vector<float> w(num_point, 0);   // free surface h + b
    vector<float> u(num_point, 0);

    // curr_q[j] = {h, hu}
    vector<vector<float>> curr_q(num_point, vector<float>(2));
    vector<vector<float>> next_q(num_point, vector<float>(2));
    vector<vector<float>> F_half(num_point, vector<float>(2));   // F_half[j] = F_{j+1/2}

    for (int j = 0; j < num_point; j++){
        curr_q[j] = {h0[j], h0[j]*u0[j]};
    }

    // save bathymetry
    ofstream bfile("output/bathy.txt");
    writeTo(&bfile, &b);

    for (int n = 0; n <= iterations; n++){
        // write to file
        for (int j = 0; j < num_point; j++){
            w[j] = curr_q[j][0] + b[j];
            u[j] = curr_q[j][1]/curr_q[j][0];
        }
        ofstream file("output/bathymetry/lax_friedrich" + to_string(n) + ".txt");
        writeTo(&file, &w);
        writeTo(&file, &u);
        file.close();

        if (n == iterations) break;

        // numerical fluxes at the interfaces j+1/2 with periodic domain
        for (int j = 0; j < num_point; j++){
            int j_right = (j+1)%num_point;
            float s = max(speed(curr_q[j]), speed(curr_q[j_right]));
            vector<float> Fj  = flux(curr_q[j]);
            vector<float> Fj_right = flux(curr_q[j_right]);
            for (int k = 0; k < 2; k++){
                F_half[j][k] = 0.5f*(Fj[k] + Fj_right[k]) - 0.5f*s*(curr_q[j_right][k] - curr_q[j][k]);
            }
        }

        // update
        for (int j = 0; j < num_point; j++){
            int j_left = (j-1+num_point)%num_point;

            float b_x = (b[(j+1)%num_point] - b[j_left])/(2*delta_x);    // centered difference
            float force = g*curr_q[j][0]*b_x;

            next_q[j][0] = curr_q[j][0] - nu*(F_half[j][0] - F_half[j_left][0]);
            next_q[j][1] = curr_q[j][1] - nu*(F_half[j][1] - F_half[j_left][1]) - delta_t*force;
        }

        curr_q = next_q;
    }
}

int main()
{
    const int N = 200;
    const int T = 2000;
    const float delta_x = 1./N;          // periodic grid: N points, x = 0 and x = 1 are the same point
    const float delta_t = 0.0005;        // need dt*max(|u|+c)/dx <= 1

    vector<float> w0(N);
    vector<float> u0(N);
    vector<float> b(N);
    vector<float> h0(N);

    for (int j = 0; j < N; j++){
        float x = j*delta_x;
        w0[j] = 3.0*x*(1-x)+1;                                    // symmetric IC
        // w0[j] = 6.0*x*x*(1-x)+1;                               // asymmetric IC 
        // b[j] = 0.25*sin(pi*x);                                   // bathy1
        // b[j] = x*sin(pi*x);                                      // bathy2
        // b[j] = x*fabs(sin(3*pi*x));                              // bathy3
        // b[j] = 250*x*x*(x-(1/2.))*(x-(1/2.))*(x-1)*(x-1);        // bathy4
        b[j] = 250*x*x*(x-(3/7.))*(x-(3/7.))*(x-1)*(x-1);           // bathy5
        h0[j] = w0[j] - b[j];            

        u0[j] = 0;
    }

    solve(h0, u0, b, delta_x, delta_t, N, T);

    return 0;
}
