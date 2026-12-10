import numpy as np
import matplotlib.pyplot as plt

n1 = 1.0    # air
n2 = 1.33   # water


theta_deg = np.linspace(0, 89.9, 500)
theta_i = np.radians(theta_deg)

cos_i = np.cos(theta_i)

sin_t = (n1/n2) * np.sin(theta_i)
cos_t = np.sqrt(1 - sin_t ** 2)

r_s = ((n1 * cos_i - n2 * cos_t)/(n1 * cos_i + n2 * cos_t))**2
r_p = ((n1 * cos_t - n2 * cos_i)/(n1 * cos_t + n2 * cos_i))**2
r = (r_s + r_p) / 2

# Schlick

r_o = ((n1 - n2) / (n1 + n2))**2
r_schlick = r_o + (1-r_o)*(1-cos_i)**5

plt.plot(theta_deg,r, label= "Exact Fresnel")
plt.plot(theta_deg,r_schlick, label= "Schlick")
plt.legend()
plt.xlabel("Incident angle (°)")
plt.ylabel("Reflectance")
plt.title("Schlick vs. Exact Fresnel")
plt.savefig("outputs/fresnel_compare.png", dpi=200)