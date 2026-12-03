"""Tests for scope mode (ODOO_YOLO=scope).

Scope mode connects like YOLO (standard XML-RPC endpoints, no MCP module) and
gates like standard mode, with per-model permissions from ODOO_YOLO_READ,
ODOO_YOLO_WRITE, ODOO_YOLO_CREATE and ODOO_YOLO_UNLINK.
"""

import logging
from unittest.mock import Mock, patch

import pytest

from mcp_server_odoo.access_control import (
    AccessControlError,
    AccessController,
    check_related_paths,
    document_scope_domain,
)
from mcp_server_odoo.config import ModelScope, OdooConfig, load_config, parse_model_scope
from mcp_server_odoo.error_handling import ValidationError
from mcp_server_odoo.tools import OdooToolHandler, register_tools

ODOO_URL = "http://localhost:8069"


def scope_config(read="", write="", create="", unlink="", **kwargs) -> OdooConfig:
    return OdooConfig(
        url=ODOO_URL,
        username="agent",
        api_key="key",
        database="db",
        yolo_mode="scope",
        yolo_read=read,
        yolo_write=write,
        yolo_create=create,
        yolo_unlink=unlink,
        **kwargs,
    )


# The CRP24 configuration from task 20717
def crp24_config(**overrides) -> OdooConfig:
    values = {
        "read": "*",
        "write": "account.move,account.move.line",
        "create": "",
        "unlink": "",
    }
    values.update(overrides)
    return scope_config(**values)


class TestParseModelScope:
    def test_empty(self):
        scope, invalid = parse_model_scope("")
        assert scope.is_empty
        assert invalid == []

    def test_list_is_trimmed_and_empty_items_dropped(self):
        scope, invalid = parse_model_scope(" account.move , ,account.move.line,")
        assert scope.models == frozenset({"account.move", "account.move.line"})
        assert not scope.all_models
        assert invalid == []

    def test_star_means_every_model(self):
        scope, _ = parse_model_scope("*")
        assert scope.all_models
        assert scope.covers("anything.at.all")

    def test_star_in_a_list_wins(self):
        scope, _ = parse_model_scope("res.partner, *")
        assert scope.all_models

    def test_invalid_names_are_returned_not_raised(self):
        scope, invalid = parse_model_scope("account.move, Account Move, res..partner")
        assert scope.models == frozenset({"account.move"})
        assert invalid == ["Account Move", "res..partner"]

    def test_describe(self):
        assert ModelScope().describe() == "(none)"
        assert ModelScope(all_models=True).describe() == "*"
        assert ModelScope(models=frozenset({"b.b", "a.a"})).describe() == "a.a,b.b"


class TestScopeConfig:
    def test_scope_mode_flags(self):
        config = crp24_config()
        assert config.is_scope_mode
        # Transport: standard XML-RPC endpoints, like YOLO
        assert config.is_yolo_enabled
        assert config.get_endpoint_paths()["object"] == "/xmlrpc/2/object"
        # Access control: gated
        assert not config.bypasses_access_control
        # call_model_method stays full-YOLO only
        assert not config.is_write_allowed
        assert config.scope_error is None

    def test_read_and_full_yolo_bypass_access_control(self):
        for mode in ("read", "true"):
            config = OdooConfig(url=ODOO_URL, username="u", password="p", yolo_mode=mode)
            assert config.bypasses_access_control
            assert not config.is_scope_mode

    def test_standard_mode_is_neither(self):
        config = OdooConfig(url=ODOO_URL, api_key="k")
        assert not config.bypasses_access_control
        assert not config.is_scope_mode

    def test_lists_parsed(self):
        config = crp24_config(create="account.move.line")
        assert config.scope_for("read").all_models
        assert config.scope_for("write").models == frozenset({"account.move", "account.move.line"})
        assert config.scope_for("create").models == frozenset({"account.move.line"})
        assert config.scope_for("unlink").is_empty
        assert config.scope_for("delete") == config.scope_for("unlink")

    def test_defaults_are_empty_and_that_is_an_error(self):
        config = scope_config()
        assert all(config.scope_for(op).is_empty for op in ("read", "write", "create", "unlink"))
        assert "needs at least one model" in config.scope_error

    def test_read_only_scope_is_valid(self):
        config = scope_config(read="res.partner")
        assert config.scope_error is None

    def test_write_outside_read_is_an_error(self):
        config = scope_config(read="res.partner", write="account.move,res.partner")
        assert config.scope_error == (
            "ODOO_YOLO_WRITE lists account.move, which ODOO_YOLO_READ does not cover"
        )

    def test_create_and_unlink_outside_read_are_errors(self):
        config = scope_config(read="res.partner", create="sale.order", unlink="sale.order.line")
        assert "ODOO_YOLO_CREATE lists sale.order" in config.scope_error
        assert "ODOO_YOLO_UNLINK lists sale.order.line" in config.scope_error

    def test_star_needs_star_in_read(self):
        config = scope_config(read="res.partner", write="*")
        assert config.scope_error == "ODOO_YOLO_WRITE=* needs ODOO_YOLO_READ=*"

    def test_star_accepted_everywhere(self, caplog):
        with caplog.at_level(logging.WARNING, logger="mcp_server_odoo.config"):
            config = scope_config(read="*", write="*", create="*", unlink="*")
        assert config.scope_error is None
        assert "ODOO_YOLO_WRITE=*" in caplog.text
        assert "ODOO_YOLO_CREATE=*" in caplog.text
        assert "ODOO_YOLO_UNLINK=*" in caplog.text
        assert "full access" in caplog.text

    def test_star_in_read_only_does_not_warn(self, caplog):
        with caplog.at_level(logging.WARNING, logger="mcp_server_odoo.config"):
            crp24_config()
        assert "is allowed on EVERY model" not in caplog.text

    def test_invalid_model_name_is_an_error(self):
        config = scope_config(read="*", write="Account Move")
        assert "ODOO_YOLO_WRITE has invalid model names: 'Account Move'" in config.scope_error

    def test_errors_are_joined(self):
        config = scope_config(read="res.partner", write="a.b", create="c.d")
        assert config.scope_error.count(";") == 1

    def test_scope_error_does_not_raise(self):
        # The server must still start: an error is recorded, not raised
        scope_config(read="", write="account.move")

    def test_lists_ignored_outside_scope_mode(self, caplog):
        with caplog.at_level(logging.WARNING, logger="mcp_server_odoo.config"):
            config = OdooConfig(
                url=ODOO_URL, username="u", password="p", yolo_mode="read", yolo_write="x.y"
            )
        assert config.scope_error is None
        assert config.scopes == {}
        assert "ODOO_YOLO_WRITE ignored" in caplog.text

    def test_describe_scope(self):
        assert crp24_config().describe_scope() == (
            "ODOO_YOLO_READ=*, ODOO_YOLO_WRITE=account.move,account.move.line, "
            "ODOO_YOLO_CREATE=(none), ODOO_YOLO_UNLINK=(none)"
        )

    def test_mode_description(self):
        assert crp24_config().yolo_mode_description == "SCOPED"

    def test_load_config_reads_env(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ODOO_URL", ODOO_URL)
        monkeypatch.setenv("ODOO_USER", "agent")
        monkeypatch.setenv("ODOO_API_KEY", "key")
        monkeypatch.setenv("ODOO_YOLO", "scope")
        monkeypatch.setenv("ODOO_YOLO_READ", "*")
        monkeypatch.setenv("ODOO_YOLO_WRITE", "account.move")
        monkeypatch.setenv("ODOO_YOLO_CREATE", "account.move.line")
        monkeypatch.setenv("ODOO_YOLO_UNLINK", "")
        config = load_config()
        assert config.is_scope_mode
        assert config.scope_for("write").models == frozenset({"account.move"})
        assert config.scope_for("create").models == frozenset({"account.move.line"})
        assert config.scope_error is None

    @pytest.mark.parametrize("value", ["scope", "SCOPE", "scoped", " Scope "])
    def test_load_config_accepts_scope_spellings(self, monkeypatch, tmp_path, value):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ODOO_URL", ODOO_URL)
        monkeypatch.setenv("ODOO_USER", "agent")
        monkeypatch.setenv("ODOO_API_KEY", "key")
        monkeypatch.setenv("ODOO_YOLO", value)
        monkeypatch.setenv("ODOO_YOLO_READ", "*")
        assert load_config().yolo_mode == "scope"

    def test_scope_mode_needs_a_username_like_yolo(self):
        with pytest.raises(ValueError, match="YOLO mode requires"):
            OdooConfig(url=ODOO_URL, password="p", yolo_mode="scope", yolo_read="*")


class TestScopeAccessControl:
    @pytest.fixture
    def controller(self):
        return AccessController(crp24_config(create="account.move.line"))

    def test_init_logs_scope_and_skips_module(self, caplog):
        with caplog.at_level(logging.WARNING, logger="mcp_server_odoo.access_control"):
            controller = AccessController(crp24_config())
        assert "SCOPED" in caplog.text
        assert "ODOO_YOLO_WRITE=account.move,account.move.line" in caplog.text
        assert "Access control bypassed" not in caplog.text
        with patch.object(controller, "_make_request") as request:
            controller.get_model_permissions("account.move")
            controller.check_operation_allowed("account.move", "write")
            request.assert_not_called()

    def test_permissions(self, controller):
        move = controller.get_model_permissions("account.move")
        assert (move.enabled, move.can_read, move.can_write, move.can_create, move.can_unlink) == (
            True,
            True,
            True,
            False,
            False,
        )
        line = controller.get_model_permissions("account.move.line")
        assert line.can_create and not line.can_unlink
        partner = controller.get_model_permissions("res.partner")
        assert partner.can_read and not partner.can_write

    @pytest.mark.parametrize(
        "operation", ["read", "search", "search_read", "fields_get", "count", "search_count"]
    )
    def test_read_operations_use_read_list(self, controller, operation):
        assert controller.check_operation_allowed("res.partner", operation) == (True, None)

    def test_write_allowed_only_on_listed_models(self, controller):
        assert controller.check_operation_allowed("account.move", "write") == (True, None)
        allowed, message = controller.check_operation_allowed("res.partner", "write")
        assert not allowed
        assert message == "write not allowed on res.partner (not in ODOO_YOLO_WRITE)"

    def test_create(self, controller):
        assert controller.check_operation_allowed("account.move.line", "create")[0]
        allowed, message = controller.check_operation_allowed("account.move", "create")
        assert not allowed
        assert "ODOO_YOLO_CREATE" in message

    def test_unlink_and_delete_alias(self, controller):
        for operation in ("unlink", "delete"):
            allowed, message = controller.check_operation_allowed("account.move", operation)
            assert not allowed
            assert message == "unlink not allowed on account.move (not in ODOO_YOLO_UNLINK)"

    def test_unknown_operation_refused(self, controller):
        assert not controller.check_operation_allowed("account.move", "action_post")[0]

    def test_validate_model_access_raises(self, controller):
        with pytest.raises(AccessControlError, match="ODOO_YOLO_WRITE"):
            controller.validate_model_access("res.partner", "write")

    def test_read_list_limits_reads(self):
        controller = AccessController(scope_config(read="res.partner,account.move"))
        assert controller.check_operation_allowed("account.move", "read")[0]
        allowed, message = controller.check_operation_allowed("hr.employee", "search_read")
        assert not allowed
        assert message == "read not allowed on hr.employee (not in ODOO_YOLO_READ)"
        assert controller.is_model_enabled("res.partner")
        assert not controller.is_model_enabled("hr.employee")
        assert controller.filter_enabled_models(["res.partner", "hr.employee"]) == ["res.partner"]

    def test_enabled_models_with_read_list(self):
        controller = AccessController(
            scope_config(read="res.partner,account.move", write="account.move")
        )
        assert controller.get_enabled_models() == [
            {
                "model": "account.move",
                "name": "account.move",
                "operations": {"read": True, "write": True, "create": False, "unlink": False},
            },
            {
                "model": "res.partner",
                "name": "res.partner",
                "operations": {"read": True, "write": False, "create": False, "unlink": False},
            },
        ]

    def test_enabled_models_with_read_star_is_the_all_models_sentinel(self, controller):
        assert controller.get_enabled_models() == []
        assert controller.is_model_enabled("anything.goes")


class TestScopeDocumentDomain:
    def test_reads_unscoped_with_read_star(self):
        assert document_scope_domain("mail.message", crp24_config(), Mock()) is None

    def test_writes_scoped_to_write_list(self):
        assert document_scope_domain("mail.message", crp24_config(), Mock(), "write") == [
            "|",
            ("model", "=", False),
            ("model", "in", ["account.move", "account.move.line"]),
        ]

    def test_reads_scoped_to_read_list(self):
        config = scope_config(read="res.partner")
        assert document_scope_domain("ir.attachment", config, Mock()) == [
            "|",
            ("res_model", "=", False),
            ("res_model", "in", ["res.partner"]),
        ]

    def test_empty_list_admits_only_ownerless_rows(self):
        assert document_scope_domain("ir.attachment", crp24_config(), Mock(), "unlink") == [
            ("res_model", "=", False)
        ]

    def test_other_models_unscoped(self):
        assert document_scope_domain("res.partner", crp24_config(), Mock(), "write") is None


class TestScopeRelatedPaths:
    def test_read_star_skips_the_walk(self):
        connection = Mock()
        check_related_paths(
            connection, Mock(), crp24_config(), "res.partner", [["user_ids.name", "=", "x"]]
        )
        connection.fields_get.assert_not_called()

    def test_read_list_refuses_an_unlisted_relation(self):
        config = scope_config(read="res.partner")
        connection = Mock()
        connection.fields_get.side_effect = lambda model: {
            "res.partner": {"user_ids": {"type": "one2many", "relation": "res.users"}},
            "res.users": {"name": {"type": "char"}},
        }[model]
        with pytest.raises(ValidationError, match="reads res.users"):
            check_related_paths(
                connection,
                AccessController(config),
                config,
                "res.partner",
                [["user_ids.name", "=", "x"]],
            )


# Field metadata for the mocked Odoo 13 vendor bill
FIELDS = {
    "account.move": {
        "ref": {"type": "char"},
        "partner_id": {"type": "many2one", "relation": "res.partner"},
        "invoice_line_ids": {"type": "one2many", "relation": "account.move.line"},
        "line_ids": {"type": "one2many", "relation": "account.move.line"},
        "message_ids": {"type": "one2many", "relation": "mail.message"},
    },
    "account.move.line": {
        "name": {"type": "char"},
        "account_id": {"type": "many2one", "relation": "account.account"},
        "analytic_tag_ids": {"type": "many2many", "relation": "account.analytic.tag"},
    },
    "res.partner": {"name": {"type": "char"}},
}


class TestScopeWriteTools:
    """Write tools with a real scope AccessController and a mocked Odoo."""

    @pytest.fixture
    def connection(self):
        conn = Mock()
        conn.is_authenticated = True
        conn.fields_get.side_effect = lambda model: FIELDS.get(model, {})
        conn.search_count.return_value = 1
        conn.write.return_value = True
        conn.create.return_value = 99
        conn.unlink.return_value = True
        conn.read.return_value = [{"id": 7, "display_name": "BILL/2026/0007"}]
        conn.build_record_url.side_effect = lambda model, record_id: (
            f"{ODOO_URL}/{model}/{record_id}"
        )
        return conn

    def handler(self, connection, config):
        app = Mock()
        app.tool = Mock(side_effect=lambda **kwargs: lambda func: func)
        return OdooToolHandler(app, connection, AccessController(config), config)

    @pytest.mark.asyncio
    async def test_update_on_write_model(self, connection):
        handler = self.handler(connection, crp24_config())
        result = await handler._handle_update_record_tool("account.move", 7, {"ref": "INV-1"})
        assert result["success"] is True
        connection.write.assert_called_once()
        assert connection.write.call_args[0][:3] == ("account.move", [7], {"ref": "INV-1"})

    @pytest.mark.asyncio
    async def test_update_on_read_only_model_refused(self, connection):
        handler = self.handler(connection, crp24_config())
        with pytest.raises(ValidationError, match="not in ODOO_YOLO_WRITE"):
            await handler._handle_update_record_tool("res.partner", 3, {"name": "X"})
        connection.write.assert_not_called()

    @pytest.mark.asyncio
    async def test_nested_line_update_allowed(self, connection):
        handler = self.handler(connection, crp24_config())
        values = {"invoice_line_ids": [[1, 11, {"account_id": 5}]]}
        await handler._handle_update_record_tool("account.move", 7, values)
        connection.write.assert_called_once()

    @pytest.mark.asyncio
    async def test_nested_create_refused_without_create(self, connection):
        handler = self.handler(connection, crp24_config())
        values = {"invoice_line_ids": [[0, 0, {"name": "Extra"}]]}
        with pytest.raises(ValidationError) as excinfo:
            await handler._handle_update_record_tool("account.move", 7, values)
        message = str(excinfo.value)
        assert "would create account.move.line records" in message
        assert "ODOO_YOLO_CREATE" in message
        connection.write.assert_not_called()

    @pytest.mark.asyncio
    async def test_nested_create_allowed_with_create(self, connection):
        handler = self.handler(connection, crp24_config(create="account.move.line"))
        values = {"invoice_line_ids": [[0, 0, {"name": "Extra"}]]}
        await handler._handle_update_record_tool("account.move", 7, values)
        connection.write.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "commands",
        [[[2, 11]], [[3, 11]], [[5]], [[6, 0, [11]]]],
        ids=["delete", "unlink-from-o2m", "clear", "set"],
    )
    async def test_nested_removal_refused_without_unlink(self, connection, commands):
        handler = self.handler(connection, crp24_config())
        with pytest.raises(ValidationError, match="ODOO_YOLO_UNLINK"):
            await handler._handle_update_record_tool(
                "account.move", 7, {"invoice_line_ids": commands}
            )
        connection.write.assert_not_called()

    @pytest.mark.asyncio
    async def test_nested_update_of_unlisted_comodel_refused(self, connection):
        handler = self.handler(connection, scope_config(read="*", write="account.move"))
        values = {"invoice_line_ids": [[1, 11, {"account_id": 5}]]}
        with pytest.raises(ValidationError, match="would change account.move.line"):
            await handler._handle_update_record_tool("account.move", 7, values)
        connection.write.assert_not_called()

    @pytest.mark.asyncio
    async def test_many2many_link_on_line_is_a_write_on_the_line_only(self, connection):
        handler = self.handler(connection, crp24_config())
        await handler._handle_update_record_tool(
            "account.move.line", 11, {"analytic_tag_ids": [[6, 0, [1, 2]]]}
        )
        connection.write.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_record_refused_without_create(self, connection):
        handler = self.handler(connection, crp24_config())
        with pytest.raises(ValidationError, match="ODOO_YOLO_CREATE"):
            await handler._handle_create_record_tool("account.move", {"ref": "X"})
        connection.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_record_refused_without_unlink(self, connection):
        handler = self.handler(connection, crp24_config())
        with pytest.raises(ValidationError, match="ODOO_YOLO_UNLINK"):
            await handler._handle_delete_record_tool("account.move", 7)
        connection.unlink.assert_not_called()

    @pytest.mark.asyncio
    async def test_post_message_needs_write(self, connection):
        handler = self.handler(connection, crp24_config())
        with pytest.raises(ValidationError, match="ODOO_YOLO_WRITE"):
            await handler._handle_post_message_tool(
                "res.partner", 3, "Note", "note", "comment", None, None, False
            )
        connection.execute_kw.assert_not_called()

    @pytest.mark.asyncio
    async def test_post_message_on_write_model(self, connection):
        connection.get_major_version.return_value = 13
        connection.execute_kw.return_value = 501
        handler = self.handler(connection, crp24_config())
        await handler._handle_post_message_tool(
            "account.move", 7, "Checked vendor and dates", "note", "comment", None, None, False
        )
        args = connection.execute_kw.call_args[0]
        assert args[:3] == ("account.move", "message_post", [7])

    def test_call_model_method_not_registered(self, connection):
        config = crp24_config(enable_method_calls=True)
        names = []
        app = Mock()

        def tool(**kwargs):
            def decorator(func):
                names.append(func.__name__)
                return func

            return decorator

        app.tool = tool
        register_tools(app, connection, AccessController(config), config)
        assert "update_record" in names
        assert "call_model_method" not in names


class TestScopeListTools:
    @pytest.fixture
    def connection(self):
        conn = Mock()
        conn.is_authenticated = True
        conn.fields_get.return_value = {}
        conn.search_read.return_value = [
            {"model": "account.move", "name": "Journal Entry"},
            {"model": "res.partner", "name": "Contact"},
        ]
        return conn

    def handler(self, connection, config):
        return OdooToolHandler(Mock(), connection, AccessController(config), config)

    @pytest.mark.asyncio
    async def test_list_models_reports_scope_and_per_model_operations(self, connection):
        result = await self.handler(connection, crp24_config())._handle_list_models_tool()
        meta = result["yolo_mode"]
        assert meta["level"] == "scope"
        assert meta["description"] == "SCOPED"
        assert meta["operations"] == {
            "read": True,
            "write": False,
            "create": False,
            "unlink": False,
        }
        assert meta["scope"]["ODOO_YOLO_WRITE"] == "account.move,account.move.line"
        operations = {row["model"]: row["operations"] for row in result["models"]}
        assert operations["account.move"]["write"] is True
        assert operations["res.partner"]["write"] is False

    @pytest.mark.asyncio
    async def test_list_models_with_read_list_queries_only_those(self, connection):
        config = scope_config(read="res.partner,account.move", write="account.move")
        await self.handler(connection, config)._handle_list_models_tool()
        domain = connection.search_read.call_args[0][1]
        assert domain == [("model", "in", ["account.move", "res.partner"])]

    @pytest.mark.asyncio
    async def test_list_models_warns_about_star(self, connection):
        config = scope_config(read="*", write="*")
        result = await self.handler(connection, config)._handle_list_models_tool()
        assert "ODOO_YOLO_WRITE is *" in result["yolo_mode"]["warning"]

    @pytest.mark.asyncio
    async def test_resource_templates_list_read_models(self, connection):
        config = scope_config(read="res.partner,account.move")
        result = await self.handler(connection, config)._handle_list_resource_templates_tool()
        assert result["enabled_models"] == ["account.move", "res.partner"]


class TestScopeErrorInServer:
    """A bad scope starts the server; every call returns the error."""

    @pytest.fixture
    def server(self):
        from mcp_server_odoo.server import OdooMCPServer
        from tests.test_server_foundation import _FakeConnection

        config = scope_config(read="res.partner", write="account.move")
        fake = _FakeConnection()
        with patch("mcp_server_odoo.server.OdooConnection", return_value=fake):
            server = OdooMCPServer(config)
            server._fake = fake
            yield server

    def test_instructions_carry_the_error(self, server):
        assert "Odoo MCP is misconfigured" in server.app.instructions
        assert "ODOO_YOLO_WRITE lists account.move" in server.app.instructions

    @pytest.mark.asyncio
    async def test_tools_listed_but_every_call_refused_without_odoo(self, server):
        from mcp import Client

        async with server._odoo_lifespan(server.app):
            assert server._fake.connect_calls == 0

        async with Client(server.app, mode="legacy") as client:
            tools = await client.list_tools()
            assert "search_records" in {tool.name for tool in tools.tools}
            result = await client.call_tool("search_records", {"model": "res.partner"})
            with pytest.raises(Exception, match="misconfigured"):
                await client.read_resource("odoo://res.partner/count")

        assert result.is_error
        text = result.content[0].text
        assert "Odoo MCP is misconfigured" in text
        assert "ODOO_YOLO_WRITE lists account.move, which ODOO_YOLO_READ does not cover" in text
        assert "workspace administrator" in text
        assert server._fake.connect_calls == 0

    def test_valid_scope_has_no_error_in_instructions(self):
        from mcp_server_odoo.server import OdooMCPServer
        from tests.test_server_foundation import _FakeConnection

        with patch("mcp_server_odoo.server.OdooConnection", return_value=_FakeConnection()):
            server = OdooMCPServer(crp24_config())
        assert "misconfigured" not in server.app.instructions
