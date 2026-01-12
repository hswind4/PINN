import torch
import torch.nn as nn

class PINN(nn.Module):
    def __init__(self, model):
        super(PINN, self).__init__()
        self.model = model

    def forward(self, inputs):
        x, y = inputs[:, 0:1], inputs[:, 1:2]
        X = torch.cat([x, y], dim=1)
        out = self.model(X)
        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3]
        return u,v,p

    def physics_loss(self, inputs):
        # Example physics loss: enforce a simple differential equation
        x, y = inputs[:, 0:1], inputs[:, 1:2]
        X = torch.cat([x, y], dim=1)
        u,v,p = self.model(x)

        u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        physics_residual = u_xx + u  # Example: u_xx + u = 0
        return torch.mean(physics_residual**2)



    def loss_fn(model, X_f, X_b, u_b, v_b, nu):
        # Make sure we can take derivatives wrt X_f
        X_f = X_f.clone().detach().requires_grad_(True)

        # -------- PDE residuals on collocation points --------
        u, v, p = model(X_f)           # each (Nf,1)

        # First derivatives wrt (x,y)
        du = gradients(u, X_f)         # (Nf,2) -> [u_x, u_y]
        dv = gradients(v, X_f)         # (Nf,2) -> [v_x, v_y]
        dp = gradients(p, X_f)         # (Nf,2) -> [p_x, p_y]

        u_x, u_y = du[:, 0:1], du[:, 1:2]
        v_x, v_y = dv[:, 0:1], dv[:, 1:2]
        p_x, p_y = dp[:, 0:1], dp[:, 1:2]

        # Second derivatives
        u_xx = gradients(u_x, X_f)[:, 0:1]
        u_yy = gradients(u_y, X_f)[:, 1:2]
        v_xx = gradients(v_x, X_f)[:, 0:1]
        v_yy = gradients(v_y, X_f)[:, 1:2]

        # Continuity and momentum residuals (steady incompressible NS)
        continuity = u_x + v_y
        momentum_u = u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
        momentum_v = u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)

        f_pde = (continuity**2).mean() + (momentum_u**2).mean() + (momentum_v**2).mean()

        # -------- Boundary condition loss --------
        u_pred_b, v_pred_b, _ = model(X_b)  # (Nb,1)
        bc_loss = ((u_pred_b - u_b)**2).mean() + ((v_pred_b - v_b)**2).mean()

        total_loss = f_pde + bc_loss
        return total_loss, f_pde.detach(), bc_loss.detach()


def gradients(y, x, create_graph=True, retain_graph=True):
    """
    y: (N,1) or (N,)
    x: (N,2)
    return dy/dx: (N,2)
    """
    if y.dim() == 1:
        y = y.unsqueeze(1)
    grad = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=retain_graph,
        only_inputs=True
    )[0]
    return grad

# Define a simple feedforward neural network
model = nn.Sequential(
    nn.Linear(1, 20),
    nn.Tanh(),
    nn.Linear(20, 20),
    nn.Tanh(),
    nn.Linear(20, 3)
)

pinn = PINN(model)




x_min = 0 
x_max = 1
y_min = 0
y_max = 1
U_lid= 1.0

device = "cpu"  # or "cuda"
dtype = torch.float32

# 内部
N_f = 10_000
x_f = x_min + (x_max - x_min) * torch.rand((N_f, 1), device=device, dtype=dtype)
y_f = y_min + (y_max - y_min) * torch.rand((N_f, 1), device=device, dtype=dtype)

X_f_tensor = torch.cat([x_f, y_f], dim=1)  # (N_f, 2)

print(X_f_tensor.shape)  # torch.Size([10000, 2])

# 边界
N_b = 2_000  # Number of boundary points

Nb4 = N_b // 4

# Left Wall (x = x_min)
x_left = torch.full((Nb4, 1), float(x_min), device=device, dtype=dtype)
y_left = y_min + (y_max - y_min) * torch.rand((Nb4, 1), device=device, dtype=dtype)

# Right Wall (x = x_max)
x_right = torch.full((Nb4, 1), float(x_max), device=device, dtype=dtype)
y_right = y_min + (y_max - y_min) * torch.rand((Nb4, 1), device=device, dtype=dtype)

# Bottom Wall (y = y_min)
x_bottom = x_min + (x_max - x_min) * torch.rand((Nb4, 1), device=device, dtype=dtype)
y_bottom = torch.full((Nb4, 1), float(y_min), device=device, dtype=dtype)

# Top Lid (y = y_max)
x_top = x_min + (x_max - x_min) * torch.rand((Nb4, 1), device=device, dtype=dtype)
y_top = torch.full((Nb4, 1), float(y_max), device=device, dtype=dtype)

# Combine all boundary points -> (N_b, 2)
X_b_tensor = torch.cat([
    torch.cat([x_left,   y_left],   dim=1),
    torch.cat([x_right,  y_right],  dim=1),
    torch.cat([x_bottom, y_bottom], dim=1),
    torch.cat([x_top,    y_top],    dim=1),
], dim=0)


u_top = U_lid * torch.ones((N_b // 4, 1), dtype=torch.float32)
v_top = torch.zeros((N_b // 4, 1), dtype=torch.float32)

u_side = torch.zeros((3 * N_b // 4, 1), dtype=torch.float32)
v_side = torch.zeros((3 * N_b // 4, 1), dtype=torch.float32)

u_b_tensor = torch.cat([u_side, u_top], axis=0)
v_b_tensor = torch.cat([v_side, v_top], axis=0)

print(X_b_tensor.shape)  # torch.Size([2000, 2])

# Example input
x = torch.linspace(0, 1, 100).view(-1, 1)

# Forward pass
u_pred, v_pred, p_pred = pinn(x)

# Compute physics loss
loss = pinn.physics_loss(x)
print(f'Physics Loss: {loss.item()}')