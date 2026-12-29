"""Small deterministic tests comparing V31 with V25 and the original CPU reference."""
import torch
from sparse_bp import require, select, use_sparse

def main():
    wrapper=select()
    from surfnet.infer import bp
    from cpu25 import accelerated
    eager_solve=bp.solve
    torch.manual_seed(3100139)
    wrapper.build()
    old=wrapper.func
    from unittest.mock import patch
    count=0
    with torch.inference_mode():
        for threads in (1,):
            torch.set_num_threads(threads)
            with use_sparse(wrapper) as op, accelerated(sampling=False):
                for i in range(72):
                    b,h,w,k=1+i%3,2+i%8,2+(i*3)%10,[2,3,7,9,13,39,41,97,161,255,256,11][i%12]
                    valid=torch.rand(b,h,w)>[0.,.1,.5,.95,1.,.2,.3][i%7]
                    cost=torch.randn(b,k,w,h).transpose(-1,-2)
                    if i%7==5: cost.zero_()
                    if i%2:cost.masked_fill_(~valid[:,None],float('nan'))
                    x=torch.randn(b,h,w-1)*3
                    y=torch.randn(b,h-1,w)*3
                    values=[-1e6,-256.,-1.,-0.,0.,1e-8,5e-7,1e-6,1.0000001,255.,1e6]
                    if i%4==0:x.fill_(values[(i//4)%len(values)])
                    if i%4==1:y.fill_(values[(i//4)%len(values)])
                    pin=torch.where(torch.rand(b,h,w)>.5,torch.rand(b,h,w)*(k-1),torch.nan)
                    args=(cost,valid,x if i%8 else None,y if i%9 else None,[.15,.3,0.,1.][i%4],
                          float(i%11),i%9,[0.,.1,.5,.75,1.][i%5],pin if i%3 else None)
                    dispatch=bp.solve
                    with patch.object(wrapper,"func",wraps=wrapper.func) as calls:
                        check=dispatch(*args)
                        require(calls.call_count==1, "candidate did not run exactly once")
                    with patch.object(wrapper,"func",old):
                        dense=dispatch(*args)
                    # Use the original reference captured before entering the context.
                    eager=eager_solve(*args)
                    for key in ("label","margin","belief"):
                        for other in (dense,eager):
                            want=other[key].contiguous()
                            actual=check[key].contiguous()
                            require(want.dtype==actual.dtype and want.shape==actual.shape and
                                    want.numpy().tobytes()==actual.numpy().tobytes(),(i,threads,key))
                        count+=check[key].numel()
                require(op.last_bytes()>0,"candidate did not run")
                # The wrapper converts finite Float64 shifts to Float32.
                # Beyond the FP32 range V25 marks the whole edge out of range.
                huge=torch.full_like(x, 1.e100, dtype=torch.float64)
                actual=bp.solve(cost,valid,huge,y,iters=3)
                with patch.object(wrapper,"func",old):
                    dense=bp.solve(cost,valid,huge,y,iters=3)
                for key in actual:
                    require(actual[key].numpy().tobytes()==dense[key].numpy().tobytes(),key)
            require(wrapper.func is old and bp.solve is eager_solve,"dispatch leaked")
    print("PASS 72 cases, 1 thread,",count,"elements matched both implementations bit for bit")

if __name__=="__main__":
    main()
