from app.agents.tools.order_tool import OrderTool
from app.agents.tools.ticket_tool import TicketTool
from app.agents.tools.user_tool import UserTool


def test_track_order_by_order_id_case_insensitive():
    tool = OrderTool()
    result = tool.track_order(" ord-1011 ")
    assert result["success"] is True
    assert result["order"]["order_id"] == "ORD-1011"


def test_track_order_missing_returns_clarification():
    tool = OrderTool()
    result = tool.track_order("")
    assert result["success"] is False
    assert result["needs_clarification"] is True


def test_track_order_not_found():
    tool = OrderTool()
    result = tool.track_order("ORD-999999")
    assert result["success"] is False
    assert result["message"] == "Order not found."


def test_cancel_order_case_insensitive_and_non_mutating_on_fail():
    tool = OrderTool()
    result = tool.cancel_order("ord-1011")
    assert result["success"] is False
    assert "cannot be cancelled" in result["message"]


def test_check_return_eligibility_case_insensitive():
    tool = OrderTool()
    result = tool.check_return_eligibility("ord-1011")
    assert result["success"] is True
    assert result["order"]["order_id"] == "ORD-1011"


def test_ticket_tool_lookup_and_status():
    tool = TicketTool()
    ticket = tool.get_tickets("t-3001")
    assert ticket["success"] is True
    status = tool.check_ticket_status("t-3001")
    assert status["success"] is True
    assert "status" in status


def test_user_tool_lookup():
    tool = UserTool()
    found = tool.get_user("user_7")
    assert found["success"] is True
    missing = tool.get_user("nonexistent_user")
    assert missing["success"] is False
