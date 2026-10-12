"""共享任务步进：接触停止必须中断任务，不能被 HOLD 误当作到达。"""


def task_step(demo, ticket=None):
    if ticket is None:
        ticket = demo.safety_ticket()
    demo.check_operation_safety(ticket)
    result = demo.step()
    demo.check_operation_safety(ticket)
    return result
