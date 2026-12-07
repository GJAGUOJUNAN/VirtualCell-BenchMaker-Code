import os,json
os.environ['JAX_PLATFORM_NAME']='cpu'
from resource_lease import acquire_cpu_block
lease,lock=acquire_cpu_block(8)
import jax,jax.numpy as jnp
x=jnp.arange(8,dtype=jnp.float32);r={'state':x*x,'grads':None,'logs':{'loss':jnp.sum(x)}};out=jax.block_until_ready((r,None,{}));assert float(out[0]['logs']['loss'])==28.
print(json.dumps(dict(status='JAX_PYTREE_UPDATE_BARRIER_API_PASS',jax_version=jax.__version__,cpu_resource_lease=lease)))
